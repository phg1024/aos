package agentflow_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// stepFunc scripts one agent: it gets the process asking and how many
// steps that process has taken before, and returns the next action.
type stepFunc func(ctx context.Context, process kernel.Process, step int) (runtime.GenerateAction, error)

// scriptBackend answers each process from its agent's script, counting
// steps per process; it is safe for concurrent processes.
type scriptBackend struct {
	script stepFunc
	mu     *sync.Mutex
	steps  map[string]int
}

func (b scriptBackend) Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	b.mu.Lock()
	step := b.steps[request.Process.PID]
	b.steps[request.Process.PID]++
	b.mu.Unlock()
	action, err := b.script(ctx, request.Process, step)
	return runtime.GenerateResult{Action: action}, err
}

type scriptFactory map[string]stepFunc

func (f scriptFactory) BackendFor(agent agentflow.AgentSpec, _ agentflow.WorkflowSpec) (runtime.Backend, error) {
	script, ok := f[agent.ID]
	if !ok {
		return nil, errors.New("no script for " + agent.ID)
	}
	return scriptBackend{script: script, mu: &sync.Mutex{}, steps: map[string]int{}}, nil
}

func asyncTool(name string, args map[string]string) runtime.GenerateAction {
	return runtime.GenerateAction{Type: "tool", ToolCall: &runtime.ToolCall{Name: name, Args: args}}
}

func asyncExit(code int, reason string) runtime.GenerateAction {
	return runtime.GenerateAction{Type: "exit", ExitStatus: &kernel.ExitStatus{Code: code, Reason: reason}}
}

func asyncSpec(maxParallel int) agentflow.WorkflowSpec {
	return agentflow.WorkflowSpec{
		Name:        "async",
		EntryAgent:  "supervisor",
		MaxParallel: maxParallel,
		Agents: []agentflow.AgentSpec{
			{ID: "supervisor", SystemPrompt: "Supervise.", AllowedAgents: []string{"worker"}, MaxSteps: 20,
				Capabilities: capability.Set{Tools: []string{"spawn_agent", agentflow.AwaitAgentsTool}}},
			{ID: "worker", SystemPrompt: "Work.", MaxSteps: 5},
		},
	}
}

type asyncHarness struct {
	k      *kernel.Kernel
	engine *agentflow.Engine
	mu     sync.Mutex
	traces []agentflow.TraceEvent
}

func newAsyncHarness(t *testing.T, scripts scriptFactory) *asyncHarness {
	t.Helper()
	root := t.TempDir()
	k, err := kernel.New(filepath.Join(root, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := artifact.New(filepath.Join(root, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	h := &asyncHarness{k: k}
	h.engine = &agentflow.Engine{
		Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Factory: scripts,
		Budget: capability.Budget{Tokens: 100000},
		Trace: func(event agentflow.TraceEvent) {
			h.mu.Lock()
			h.traces = append(h.traces, event)
			h.mu.Unlock()
		},
	}
	return h
}

func (h *asyncHarness) traced(kind string) []agentflow.TraceEvent {
	h.mu.Lock()
	defer h.mu.Unlock()
	var out []agentflow.TraceEvent
	for _, event := range h.traces {
		if event.Kind == kind {
			out = append(out, event)
		}
	}
	return out
}

// children lists pid's children's pids, sorted, which is spawn order.
func (h *asyncHarness) children(t *testing.T, pid string) []string {
	children, err := h.k.Children(pid)
	if err != nil {
		t.Error(err)
	}
	var pids []string
	for _, child := range children {
		pids = append(pids, child.PID)
	}
	slices.Sort(pids)
	return pids
}

func (h *asyncHarness) run(t *testing.T, spec agentflow.WorkflowSpec) agentflow.RunSummary {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	summary, err := h.engine.Run(ctx, spec, agentflow.RunRequest{Goal: "migrate"})
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	return summary
}

// awaitResults parses await_agents' results from its tool_result trace.
func awaitedPIDs(t *testing.T, events []agentflow.TraceEvent) [][]string {
	t.Helper()
	var out [][]string
	for _, event := range events {
		if !strings.HasPrefix(event.Detail, agentflow.AwaitAgentsTool+" ") {
			continue
		}
		_, done, _ := strings.Cut(event.Detail, " done=")
		done, _, _ = strings.Cut(done, " ")
		out = append(out, strings.Split(done, ","))
	}
	return out
}

// Three async workers of one agent spec run at once: each waits until all
// three have started, which a synchronous spawn could never satisfy. The
// supervisor's await_agents returns all three, each a distinct instance.
func TestAsyncChildrenRunConcurrently(t *testing.T) {
	var started sync.WaitGroup
	started.Add(3)
	var h *asyncHarness
	h = newAsyncHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			switch {
			case step < 3:
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "part", "async": "true"}), nil
			case step == 3:
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(h.children(t, p.PID), ",")}), nil
			}
			return asyncExit(0, "all merged"), nil
		},
		"worker": func(ctx context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			if step == 0 {
				started.Done()
				waited := make(chan struct{})
				go func() { started.Wait(); close(waited) }()
				select {
				case <-waited:
				case <-time.After(5 * time.Second):
					return runtime.GenerateAction{}, errors.New("workers did not run concurrently")
				}
			}
			return asyncExit(0, "done "+p.Metadata[agentflow.InstanceMetadata]), nil
		},
	})
	summary := h.run(t, asyncSpec(3))
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	pids := h.children(t, summary.EntryPID)
	if len(pids) != 3 {
		t.Fatalf("children %v", pids)
	}
	var instances []string
	for _, pid := range pids {
		child, _ := h.k.Get(pid)
		if child.State != kernel.StateExited || child.ExitStatus.Code != 0 {
			t.Errorf("%s: %s %+v", pid, child.State, child.ExitStatus)
		}
		instances = append(instances, child.Metadata[agentflow.InstanceMetadata])
	}
	slices.Sort(instances)
	if !slices.Equal(instances, []string{"worker#1", "worker#2", "worker#3"}) {
		t.Errorf("instances %v", instances)
	}
	if got := awaitedPIDs(t, h.traced("tool_result")); len(got) != 1 || !slices.Equal(got[0], pids) {
		t.Errorf("awaited %v, want %v", got, pids)
	}
	if n := len(summary.AgentRuns[0].Children); n != 3 {
		t.Errorf("supervisor's run has %d children", n)
	}
	if n := len(h.traced(agentflow.SpawnAsyncTrace)); n != 3 {
		t.Errorf("%d spawn_async traces", n)
	}
	if n := len(h.traced("delegate")) + len(h.traced("delegate_result")); n != 0 {
		t.Errorf("%d delegate traces for async children", n)
	}
	if n := len(h.traced(agentflow.AsyncResultTrace)); n != 3 {
		t.Errorf("%d async_result traces", n)
	}
}

// max_parallel bounds the running async children; await any frees a place.
func TestAsyncMaxParallelAndAwaitAny(t *testing.T) {
	release := make(chan struct{})
	var h *asyncHarness
	h = newAsyncHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			kids := h.children(t, p.PID)
			switch step {
			case 0, 1, 2: // the third is refused: two are running
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "part", "async": "true"}), nil
			case 3:
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(kids, ","), "mode": "any"}), nil
			case 4:
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "part", "async": "true"}), nil
			case 5:
				close(release)
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(kids, ",")}), nil
			}
			return asyncExit(0, "ok"), nil
		},
		"worker": func(ctx context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			// worker#1 holds until released; the others end at once.
			if p.Metadata[agentflow.InstanceMetadata] == "worker#1" {
				select {
				case <-release:
				case <-ctx.Done():
					return runtime.GenerateAction{}, ctx.Err()
				}
			}
			return asyncExit(0, "done"), nil
		},
	})
	summary := h.run(t, asyncSpec(2))
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	errs := h.traced("tool_error")
	if len(errs) != 1 || !strings.Contains(errs[0].Detail, "2 async children") || !strings.Contains(errs[0].Detail, "max_parallel is 2") {
		t.Fatalf("tool errors %+v", errs)
	}
	pids := h.children(t, summary.EntryPID)
	if len(pids) != 3 {
		t.Fatalf("children %v", pids)
	}
	awaited := awaitedPIDs(t, h.traced("tool_result"))
	if len(awaited) != 2 || !slices.Equal(awaited[0], pids[1:2]) || !slices.Equal(awaited[1], pids) {
		t.Fatalf("awaited %v (children %v)", awaited, pids)
	}
	// A child returned by two waits is handed to the supervisor's run once.
	if n := len(summary.AgentRuns[0].Children); n != 3 {
		t.Errorf("supervisor's run has %d children", n)
	}
}

// A child its spawner never waited for is cancelled when the spawner's
// session ends, and the run still ends cleanly.
func TestAsyncChildCancelledWithItsSpawner(t *testing.T) {
	h := newAsyncHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, _ kernel.Process, step int) (runtime.GenerateAction, error) {
			if step == 0 {
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "part", "async": "true"}), nil
			}
			return asyncExit(0, "left early"), nil
		},
		"worker": func(ctx context.Context, _ kernel.Process, _ int) (runtime.GenerateAction, error) {
			<-ctx.Done()
			return runtime.GenerateAction{}, ctx.Err()
		},
	})
	summary := h.run(t, asyncSpec(3))
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	pids := h.children(t, summary.EntryPID)
	child, _ := h.k.Get(pids[0])
	if child.State != kernel.StateExited || child.ExitStatus.Code != 130 {
		t.Fatalf("child %s %+v", child.State, child.ExitStatus)
	}
	// The cancelled worker is in the run's summary and traced, not dropped.
	runs := summary.AgentRuns[0].Children
	if len(runs) != 1 || runs[0].PID != pids[0] || runs[0].ExitStatus.Code != 130 || runs[0].Error == "" {
		t.Fatalf("summary children %+v", runs)
	}
	traced := h.traced(agentflow.AsyncResultTrace)
	if len(traced) != 1 || !strings.Contains(traced[0].Detail, "code=130") || !strings.Contains(traced[0].Detail, "unawaited=true") {
		t.Fatalf("traces %+v", traced)
	}
}

// failNth fails the nth backend made for agent.
type failNth struct {
	scriptFactory
	agent string
	n     int
	mu    sync.Mutex
	made  int
}

func (f *failNth) BackendFor(agent agentflow.AgentSpec, spec agentflow.WorkflowSpec) (runtime.Backend, error) {
	if agent.ID == f.agent {
		f.mu.Lock()
		f.made++
		made := f.made
		f.mu.Unlock()
		if made == f.n {
			return nil, fmt.Errorf("backend down for %s", agent.ID)
		}
	}
	return f.scriptFactory.BackendFor(agent, spec)
}

// A child that fails is returned as its own result, beside its siblings:
// one await gets all three, and each is collected exactly once.
func TestAwaitReturnsAFailedChildBesideItsSiblings(t *testing.T) {
	var h *asyncHarness
	h = newAsyncHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			switch {
			case step < 3:
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "part", "async": "true"}), nil
			case step == 3:
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(h.children(t, p.PID), ",")}), nil
			case step == 4: // asking again returns them again, and collects nothing twice
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(h.children(t, p.PID), ",")}), nil
			}
			return asyncExit(0, "ok"), nil
		},
		"worker": func(_ context.Context, p kernel.Process, _ int) (runtime.GenerateAction, error) {
			return asyncExit(0, "done"), nil
		},
	})
	// The second worker's backend cannot be made: the engine ends that run
	// with an error, not the agent with an exit of its own.
	h.engine.Factory = &failNth{scriptFactory: h.engine.Factory.(scriptFactory), agent: "worker", n: 2}
	summary := h.run(t, asyncSpec(3))
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	pids := h.children(t, summary.EntryPID)
	awaited := awaitedPIDs(t, h.traced("tool_result"))
	if len(awaited) != 2 || !slices.Equal(awaited[0], pids) || !slices.Equal(awaited[1], pids) {
		t.Fatalf("awaited %v, want all of %v twice", awaited, pids)
	}
	if errs := h.traced("tool_error"); len(errs) != 0 {
		t.Fatalf("tool errors %+v", errs)
	}
	runs := summary.AgentRuns[0].Children
	if len(runs) != 3 {
		t.Fatalf("supervisor's run has %d children", len(runs))
	}
	for _, run := range runs {
		failed := run.PID == pids[1]
		if failed != (run.Error != "") || failed != (run.ExitStatus.Code != 0) {
			t.Errorf("%s: code %d error %q", run.PID, run.ExitStatus.Code, run.Error)
		}
		if failed && !strings.Contains(run.Error, "backend down for worker") {
			t.Errorf("error %q", run.Error)
		}
		if child, _ := h.k.Get(run.PID); child.State != kernel.StateExited || child.ExitStatus.Code != run.ExitStatus.Code {
			t.Errorf("%s: kernel %s %+v", run.PID, child.State, child.ExitStatus)
		}
	}
	if n := len(h.traced(agentflow.AsyncResultTrace)); n != 3 {
		t.Errorf("%d async_result traces, want 3", n)
	}
}

// await_agents answers only for the caller's own async children.
func TestAwaitRefusesAPidNotAnAsyncChild(t *testing.T) {
	h := newAsyncHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			if step == 0 {
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": p.PID}), nil
			}
			return asyncExit(0, "ok"), nil
		},
	})
	h.run(t, asyncSpec(1))
	errs := h.traced("tool_error")
	if len(errs) != 1 || !strings.Contains(errs[0].Detail, "is not an async child of") {
		t.Fatalf("%+v", errs)
	}
}

// Without max_parallel nothing changes: spawn_agent reads no async arg, and
// a spec may not grant await_agents.
func TestAsyncOffKeepsDelegationSynchronous(t *testing.T) {
	spec := asyncSpec(0)
	if err := spec.Validate(); err == nil || !strings.Contains(err.Error(), "no max_parallel") {
		t.Fatalf("validate: %v", err)
	}
	spec.Agents[0].Capabilities.Tools = []string{"spawn_agent"}
	h := newAsyncHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, _ kernel.Process, step int) (runtime.GenerateAction, error) {
			if step == 0 {
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "part", "async": "true"}), nil
			}
			return asyncExit(0, "ok"), nil
		},
		"worker": func(context.Context, kernel.Process, int) (runtime.GenerateAction, error) {
			return asyncExit(0, "done"), nil
		},
	})
	summary := h.run(t, spec)
	errs := h.traced("tool_error")
	if len(errs) != 1 || !strings.Contains(errs[0].Detail, `does not read "async"`) {
		t.Fatalf("%+v", errs)
	}
	if pids := h.children(t, summary.EntryPID); len(pids) != 0 {
		t.Fatalf("spawned %v", pids)
	}
	if spec.MaxParallel != 0 {
		t.Fatal("spec changed")
	}
	data, _ := json.Marshal(spec)
	if strings.Contains(string(data), "max_parallel") {
		t.Fatalf("an absent max_parallel is written: %s", data)
	}
}

func TestMaxParallelRange(t *testing.T) {
	spec := asyncSpec(agentflow.MaxParallelCeiling + 1)
	if err := spec.Validate(); err == nil || !strings.Contains(err.Error(), "max_parallel") {
		t.Fatalf("validate: %v", err)
	}
	if err := asyncSpec(3).Validate(); err != nil {
		t.Fatal(err)
	}
}
