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
	var grant *workerGrant
	if isWorker(spec, call.AgentID) {
		if grant, err = e.prepareWorker(spec, grantor, call); err != nil {
			return runtime.DelegateResult{}, err
		}
	}
	s, err := e.spawnAgent(spec, childReq, call.AgentID, parent.PID, &grantor, handles, pool.instance(call.AgentID), grant)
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
		if child.err != nil {
			// Closed out here when the run failed before it could record an
			// exit, so the kernel shows how every async child ended.
			if process, err := e.Kernel.Get(s.process.PID); err == nil && process.State != kernel.StateExited {
				_, _ = e.exitProcess(s.process.PID, kernel.ExitStatus{Code: 1, Reason: child.err.Error(), Retryable: true})
			}
		}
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
			// A child that failed is its own result, beside its siblings'.
			run := e.collect(c, "")
			if onChild != nil && run != nil {
				onChild(*run)
			}
			result := e.asyncRun(c)
			results = append(results, runtime.DelegateResult{
				AgentID: result.AgentID, PID: result.PID, ExitStatus: result.ExitStatus,
				Summary: result.FinalMessage, ResultID: result.ResultID, CheckpointID: result.CheckpointID,
				Status: result.Status, Question: result.Question, PatchID: result.PatchID,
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
// waits for every one of them, and returns the runs not yet handed over:
// a failed or cancelled one too, with its error, so the run's summary
// shows it.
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
		if run := e.collect(c, " unawaited=true"); run != nil {
			runs = append(runs, *run)
		}
	}
	return runs
}

// asyncRun is an ended child's run: its own, or, where the engine ended it
// with an error, one built from the kernel's record of its exit.
func (e *Engine) asyncRun(c *asyncChild) AgentRun {
	if c.err == nil {
		return c.run
	}
	run := AgentRun{AgentID: c.agentID, PID: c.pid, ParentPID: c.parent, Error: c.err.Error(),
		ExitStatus: kernel.ExitStatus{Code: 1, Reason: c.err.Error(), Retryable: true}}
	if process, err := e.Kernel.Get(c.pid); err == nil && process.ExitStatus != nil {
		run.ExitStatus = *process.ExitStatus
	}
	return run
}

// collect hands an ended child's run over once, on its parent's goroutine,
// and traces it; nil means it was handed over before.
func (e *Engine) collect(c *asyncChild, note string) *AgentRun {
	if c.collected {
		return nil
	}
	c.collected = true
	run := e.asyncRun(c)
	detail := fmt.Sprintf("from=%s pid=%s code=%d reason=%s", run.AgentID, run.PID, run.ExitStatus.Code, run.ExitStatus.Reason)
	if run.Error != "" {
		detail += " error=" + run.Error
	}
	e.emitKernelTrace(c.agentID, c.parent, AsyncResultTrace, detail+note, run.StartEvent)
	return &run
}
