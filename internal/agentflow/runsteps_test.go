package agentflow_test

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
)

// historyFactory records each process's last history, then answers from
// its script.
type historyFactory struct {
	scripts scriptFactory
	mu      sync.Mutex
	last    map[string][]runtime.Message
}

type historyBackend struct {
	inner runtime.Backend
	f     *historyFactory
}

func (b historyBackend) Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	b.f.mu.Lock()
	b.f.last[request.Process.PID] = request.History
	b.f.mu.Unlock()
	return b.inner.Generate(ctx, request)
}

func (f *historyFactory) BackendFor(agent agentflow.AgentSpec, spec agentflow.WorkflowSpec) (runtime.Backend, error) {
	inner, err := f.scripts.BackendFor(agent, spec)
	if err != nil {
		return nil, err
	}
	return historyBackend{inner: inner, f: f}, nil
}

func (f *historyFactory) notes(pid, opener string) []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []string
	for _, message := range f.last[pid] {
		if strings.HasPrefix(message.Content, opener) {
			out = append(out, message.Content)
		}
	}
	return out
}

// Every agent's model steps come out of one run-wide pool: once it is
// used, each agent ends without another step, not retryably, wherever it
// was; the agents' steps sum to the pool.
func TestRunStepPoolSharedByEveryAgent(t *testing.T) {
	var h *asyncHarness
	f := &historyFactory{last: map[string][]runtime.Message{}, scripts: scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0, 1:
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "spin", "async": "true"}), nil
			case 2:
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(h.children(t, p.PID), ",")}), nil
			}
			return asyncExit(0, "done"), nil
		},
		// Workers never finish on their own.
		"worker": func(context.Context, kernel.Process, int) (runtime.GenerateAction, error) {
			return asyncTool("read_file", map[string]string{"path": "/nonexistent"}), nil
		},
	}}
	h = newAsyncHarness(t, nil)
	h.engine.Factory = f
	spec := asyncSpec(2)
	spec.MaxRunSteps = 12
	spec.Agents[1].MaxSteps = 50
	summary := h.run(t, spec)
	if !strings.Contains(summary.ExitStatus.Reason, "run step limit reached") {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	usage, err := agentflow.ProcessUsage(h.engine.Artifacts)
	if err != nil {
		t.Fatal(err)
	}
	total := 0
	for _, u := range usage {
		total += u.Steps
	}
	if total != 12 {
		t.Fatalf("agents took %d steps of a 12-step pool: %+v", total, usage)
	}
	pids := append([]string{summary.EntryPID}, h.children(t, summary.EntryPID)...)
	for _, pid := range pids {
		process, _ := h.k.Get(pid)
		if process.ExitStatus.Code != 1 || process.ExitStatus.Retryable || !strings.Contains(process.ExitStatus.Reason, "all 12 steps of the run's pool") {
			t.Errorf("%s exit %+v", pid, process.ExitStatus)
		}
	}
	// Within the last tenth the agents are told what is left of the pool.
	var warned bool
	for _, pid := range pids {
		if len(f.notes(pid, "budget run_steps=12")) > 0 {
			warned = true
		}
	}
	if !warned {
		t.Error("no agent was told the run's steps were running out")
	}
}

// Without max_run_steps nothing takes from a pool and the notes are as
// before.
func TestNoRunStepPoolWithoutMaxRunSteps(t *testing.T) {
	f := &historyFactory{last: map[string][]runtime.Message{}, scripts: scriptFactory{
		"supervisor": func(_ context.Context, _ kernel.Process, step int) (runtime.GenerateAction, error) {
			if step < 3 {
				return asyncTool("read_file", map[string]string{"path": "/nonexistent"}), nil
			}
			return asyncExit(0, "done"), nil
		},
	}}
	h := newAsyncHarness(t, nil)
	h.engine.Factory = f
	summary := h.run(t, asyncSpec(2))
	if summary.ExitStatus.Code != 0 || len(f.notes(summary.EntryPID, "budget run_steps=")) != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	spec := asyncSpec(2)
	spec.MaxRunSteps = -1
	if err := spec.Validate(); err == nil {
		t.Fatal("negative max_run_steps accepted")
	}
}

// fakeWall is a wall clock the test moves.
type fakeWall struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeWall) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeWall) advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

// Two async children run at once for 30 s of wall time: the root's time
// is its own wall clock, 30 s, not the children's 60 s summed, and its
// 50 s strict budget still has 20 s left.
func TestRootTimeIsWallClockUnderMaxParallel(t *testing.T) {
	wall := &fakeWall{now: time.Date(2026, 12, 8, 9, 0, 0, 0, time.UTC)}
	var arrived sync.WaitGroup
	arrived.Add(2)
	moved := make(chan struct{})
	var once sync.Once
	go func() {
		arrived.Wait()
		wall.advance(30 * time.Second)
		once.Do(func() { close(moved) })
	}()
	var h *asyncHarness
	f := &historyFactory{last: map[string][]runtime.Message{}, scripts: scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0, 1:
				return asyncTool("spawn_agent", map[string]string{"agent_id": "worker", "goal": "work", "async": "true"}), nil
			case 2:
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(h.children(t, p.PID), ",")}), nil
			}
			return asyncExit(0, "done"), nil
		},
		"worker": func(ctx context.Context, _ kernel.Process, _ int) (runtime.GenerateAction, error) {
			arrived.Done()
			select {
			case <-moved:
			case <-ctx.Done():
				return runtime.GenerateAction{}, ctx.Err()
			}
			return asyncExit(0, "worked"), nil
		},
	}}
	h = newAsyncHarness(t, nil)
	h.engine.Factory = f
	h.engine.Clock = wall.Now
	spec := asyncSpec(2)
	spec.Agents[0].Capabilities.Budget = capability.Budget{Seconds: 50, StrictTime: true}
	summary := h.run(t, spec)
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	usage, err := agentflow.ProcessUsage(h.engine.Artifacts)
	if err != nil {
		t.Fatal(err)
	}
	if got := usage[summary.EntryPID].Seconds; got != 30 {
		t.Fatalf("root used %vs, want its wall clock, 30s", got)
	}
	for _, pid := range h.children(t, summary.EntryPID) {
		if got := usage[pid].Seconds; got != 30 {
			t.Errorf("%s used %vs", pid, got)
		}
	}
	notes := f.notes(summary.EntryPID, "budget time=")
	if len(notes) == 0 || !strings.Contains(notes[len(notes)-1], "used=30s left=20s") {
		t.Fatalf("root's last time note %q", notes)
	}
}
