package agentflow

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"sync"

	"aos/internal/kernel"
	"aos/internal/runtime"
)

// Async children (spec max_parallel, Ch 16 G1). spawn_agent with
// async=true spawns the child, starts it on its own goroutine and returns
// its pid; await_agents waits for any or all of them. A process may have
// max_parallel async children running at once, several of one agent spec
// among them, each named by its instance. An async child lives no longer
// than the session of the process that spawned it: when that session ends,
// the children it did not wait for are cancelled, and collected before the
// engine closes the rest of its children.
//
// The kernel, artifact, lease and bus stores are already safe for
// concurrent use. What the engine shares between goroutines is this pool
// and the trace; each agent's drive state stays on its own goroutine,
// because a child's run is handed to its parent only on the parent's
// goroutine (await_agents, or the collection at its end).

const (
	// AwaitAgentsTool is the tool that waits for async children.
	AwaitAgentsTool = runtime.AwaitAgentsTool
	// InstanceMetadata names an async child among its agent spec's
	// instances in the run: "<agent id>#<n>", n counted from 1.
	InstanceMetadata = "instance"
	// SpawnAsyncTrace and AsyncResultTrace are an async child's start and
	// its collection by its parent.
	SpawnAsyncTrace  = "spawn_async"
	AsyncResultTrace = "async_result"
)

// ErrAsyncSpawn is an async spawn the engine refused; the delegator reads
// why and goes on.
var ErrAsyncSpawn = errors.New("async spawn refused")

// asyncPool is one run's async children.
type asyncPool struct {
	traceMu sync.Mutex

	mu        sync.Mutex
	children  map[string]*asyncChild
	order     []*asyncChild
	instances map[string]int
}

// asyncChild is one async child. run and err are written by its goroutine
// before done closes, and read only after.
type asyncChild struct {
	parent, agentID, pid string
	cancel               context.CancelFunc
	done                 chan struct{}
	run                  AgentRun
	err                  error
	// collected is set on the parent's goroutine once the run is handed to
	// it, so a child is added to the parent's runs once.
	collected bool
}

func newAsyncPool() *asyncPool {
	return &asyncPool{children: map[string]*asyncChild{}, instances: map[string]int{}}
}

func (c *asyncChild) ended() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// running counts parent's async children that have not ended.
func (p *asyncPool) running(parent string) int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, c := range p.order {
		if c.parent == parent && !c.ended() {
			n++
		}
	}
	return n
}

func (p *asyncPool) instance(agentID string) string {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.instances[agentID]++
	return fmt.Sprintf("%s#%d", agentID, p.instances[agentID])
}

func (p *asyncPool) add(c *asyncChild) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.children[c.pid] = c
	p.order = append(p.order, c)
}

func (p *asyncPool) get(pid string) *asyncChild {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.children[pid]
}

// of is parents' async children, in spawn order.
func (p *asyncPool) of(parents ...string) []*asyncChild {
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []*asyncChild
	for _, c := range p.order {
		for _, parent := range parents {
			if c.parent == parent {
				out = append(out, c)
				break
			}
		}
	}
	return out
}

// spawnAsync spawns call's agent as an async child of parent and returns
// at once with its pid.
func (e *Engine) spawnAsync(ctx context.Context, spec WorkflowSpec, req RunRequest, parent kernel.Process, call runtime.DelegateCall) (runtime.DelegateResult, error) {
	pool := e.pool
	if pool == nil || spec.MaxParallel == 0 {
		return runtime.DelegateResult{}, fmt.Errorf("%w: async=true needs the workflow's max_parallel", ErrAsyncSpawn)
	}
	if spec.Verification != nil && call.AgentID == spec.Verification.Verifier {
		return runtime.DelegateResult{}, fmt.Errorf("%w: the verifier %s is delegated to synchronously", ErrAsyncSpawn, call.AgentID)
	}
	if n := pool.running(parent.PID); n >= spec.MaxParallel {
		return runtime.DelegateResult{}, fmt.Errorf("%w: %d async children of %s are running, and max_parallel is %d; await_agents for one before spawning another", ErrAsyncSpawn, n, parent.PID, spec.MaxParallel)
	}
	// Grant from the kernel's record of the parent, not the caller's copy.
	grantor, err := e.Kernel.Get(parent.PID)
	if err != nil {
		return runtime.DelegateResult{}, err
	}
	childReq := req
	if goal := call.Goal; goal != "" {
		childReq.Goal = goal
	}
	handles := runtime.SplitHandles(call.Artifacts)
	s, err := e.spawnAgent(spec, childReq, call.AgentID, parent.PID, &grantor, handles, pool.instance(call.AgentID))
	if err != nil {
		return runtime.DelegateResult{}, err
	}
	childCtx, cancel := context.WithCancel(ctx)
	child := &asyncChild{parent: parent.PID, agentID: call.AgentID, pid: s.process.PID, cancel: cancel, done: make(chan struct{})}
	pool.add(child)
	go func() {
		defer close(child.done)
		defer cancel()
		child.run, child.err = e.runSpawned(childCtx, spec, childReq, s, parent.PID, true, nil)
	}()
	return runtime.DelegateResult{AgentID: call.AgentID, PID: s.process.PID, Status: runtime.DelegateRunning, Attached: e.attachedWord(spec, handles)}, nil
}

// awaitHandler answers await_agents for one agent's process; onChild gets
// each child's run the first time a wait returns it.
func (e *Engine) awaitHandler(onChild func(AgentRun)) runtime.AwaitHandler {
	return func(ctx context.Context, parent kernel.Process, pids []string, mode string) ([]runtime.DelegateResult, error) {
		pool := e.pool
		if pool == nil {
			return nil, fmt.Errorf("%w: async children are off in this workflow", runtime.ErrAwait)
		}
		children := make([]*asyncChild, 0, len(pids))
		for _, pid := range pids {
			c := pool.get(pid)
			if c == nil || c.parent != parent.PID {
				return nil, fmt.Errorf("%w: %s is not an async child of %s", runtime.ErrAwait, pid, parent.PID)
			}
			children = append(children, c)
		}
		if err := waitFor(ctx, children, mode == runtime.AwaitAny); err != nil {
			return nil, err
		}
		var results []runtime.DelegateResult
		for _, c := range children {
			if !c.ended() {
				continue
			}
			if c.err != nil {
				// As a synchronous spawn_agent's would be: the caller reads it.
				return nil, c.err
			}
			if !c.collected {
				c.collected = true
				if onChild != nil {
					onChild(c.run)
				}
				e.emitKernelTrace(c.agentID, parent.PID, AsyncResultTrace, fmt.Sprintf("from=%s pid=%s reason=%s", c.run.AgentID, c.run.PID, c.run.ExitStatus.Reason), c.run.StartEvent)
			}
			results = append(results, runtime.DelegateResult{
				AgentID: c.run.AgentID, PID: c.run.PID, ExitStatus: c.run.ExitStatus,
				Summary: c.run.FinalMessage, ResultID: c.run.ResultID, CheckpointID: c.run.CheckpointID,
				Status: c.run.Status, Question: c.run.Question,
			})
		}
		return results, nil
	}
}

// waitFor blocks until every child has ended, or with any until one has,
// or until ctx ends.
func waitFor(ctx context.Context, children []*asyncChild, any bool) error {
	if !any {
		for _, c := range children {
			select {
			case <-c.done:
			case <-ctx.Done():
				return context.Cause(ctx)
			}
		}
		return nil
	}
	cases := []reflect.SelectCase{{Dir: reflect.SelectRecv, Chan: reflect.ValueOf(ctx.Done())}}
	for _, c := range children {
		cases = append(cases, reflect.SelectCase{Dir: reflect.SelectRecv, Chan: reflect.ValueOf(c.done)})
	}
	if chosen, _, _ := reflect.Select(cases); chosen == 0 {
		return context.Cause(ctx)
	}
	return nil
}

// reapAsync cancels the async children of parents that are still running,
// waits for every one of them, and returns the runs not yet handed over.
func (e *Engine) reapAsync(parents ...string) []AgentRun {
	pool := e.pool
	if pool == nil {
		return nil
	}
	children := pool.of(parents...)
	for _, c := range children {
		if !c.ended() {
			c.cancel()
		}
	}
	var runs []AgentRun
	for _, c := range children {
		<-c.done
		if c.collected {
			continue
		}
		c.collected = true
		if c.err == nil {
			runs = append(runs, c.run)
		}
	}
	return runs
}
