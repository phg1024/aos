package agentflow_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/supervisor"
)

func TestParseFault(t *testing.T) {
	if f, err := agentflow.ParseFault(""); f != nil || err != nil {
		t.Fatal(f, err)
	}
	f, err := agentflow.ParseFault(" kill_after_write:2 ")
	if err != nil || f.N != 2 || f.String() != "kill_after_write:2" {
		t.Fatal(f, err)
	}
	for _, bad := range []string{"kill_after_write", "kill_after_write:0", "kill_after_write:x", "kill_worker_after_writes:1", "crash:1"} {
		if _, err := agentflow.ParseFault(bad); !errors.Is(err, agentflow.ErrFaultSpec) {
			t.Errorf("%q: %v", bad, err)
		}
	}
}

func events(t *testing.T, k *kernel.Kernel, kind string) []kernel.Event {
	all, err := k.Events()
	if err != nil {
		t.Fatal(err)
	}
	var out []kernel.Event
	for _, event := range all {
		if event.Type == kind {
			out = append(out, event)
		}
	}
	return out
}

// F: the first worker is killed at its first step after a write. It leaves
// no patch and its lease ends; the supervisor assigns the work again, the
// new attempt starts from a fresh copy without the dead worker's file, and
// its patch is applied once. run.started records the arming.
func TestFaultKillsAWorkerAfterItsWrite(t *testing.T) {
	var h *workerHarness
	h = newWorkerHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, _ kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0, 1:
				return spawnWorker("a", "A", false), nil
			case 2:
				return asyncTool(agentflow.IntegrateTool, map[string]string{"patches": strings.Join(slices.Collect(mapValues(h.patches(t))), ",")}), nil
			}
			return asyncExit(0, "done"), nil
		},
		"worker": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			ws := p.Metadata[agentflow.WorkspaceMetadata]
			if step == 0 {
				name := "x.txt"
				if p.Metadata[agentflow.AttemptMetadata] == "1" {
					name = "dead.txt"
				}
				return asyncTool("write_file", map[string]string{"path": filepath.Join(ws, "a", name), "content": "attempt " + p.Metadata[agentflow.AttemptMetadata] + "\n"}), nil
			}
			return asyncExit(0, "migrated"), nil
		},
	})
	spec := h.spec(0)
	spec.AllowFaults = true
	h.engine.Fault = &agentflow.Fault{Kind: agentflow.FaultKillAfterWrite, N: 1}
	summary := h.run(t, spec)
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	workers := h.children(t, summary.EntryPID)
	if len(workers) != 2 {
		t.Fatalf("workers %v", workers)
	}
	dead, _ := h.k.Get(workers[0])
	if dead.ExitStatus.Code != 137 || !dead.ExitStatus.Retryable || !strings.Contains(dead.ExitStatus.Reason, "fault injection") || dead.ExitStatus.Checkpoint == "" {
		t.Fatalf("killed worker exit %+v", dead.ExitStatus)
	}
	injected := events(t, h.k, agentflow.FaultInjectedEvent)
	if len(injected) != 1 || injected[0].ProcessID != workers[0] || injected[0].Data["step"] != "2" || injected[0].Data["spawn"] != "1" || injected[0].Data["writer"] != "1" {
		t.Fatalf("injected %+v", injected)
	}
	if ps := h.patches(t); len(ps) != 1 || ps["A#2"] == "" {
		t.Fatalf("patches %v", ps)
	}
	if got := h.read(t, "a/x.txt") + h.read(t, "a/dead.txt"); got != "attempt 2\n<absent>" {
		t.Fatalf("tree %q", got)
	}
	if got := accepted(t, h.k); !slices.Equal(got, []string{"A"}) {
		t.Fatalf("accepted %v", got)
	}
	started := events(t, h.k, agentflow.RunStartedEvent)
	if len(started) != 1 || started[0].Data["fault"] != "kill_after_write:1" || started[0].Data["fault_target"] != "worker" {
		t.Fatalf("run.started %+v", started)
	}
}

// F, ch16-smoke-2: the first worker writes nothing and exits. The fault
// counts writers, not spawns, so kill_after_write:1 passes it by and fires
// on the second worker, the first to write; the event names both counts.
func TestFaultSkipsAWorkerThatNeverWrites(t *testing.T) {
	var h *workerHarness
	var mu sync.Mutex
	order := map[string]int{}
	h = newWorkerHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, _ kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0:
				return spawnWorker("a", "A", false), nil
			case 1, 2:
				return spawnWorker("b", "B", false), nil
			case 3:
				return asyncTool(agentflow.IntegrateTool, map[string]string{"patches": h.patches(t)["B#2"]}), nil
			}
			return asyncExit(0, "done"), nil
		},
		"worker": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			mu.Lock()
			if _, ok := order[p.PID]; !ok {
				order[p.PID] = len(order) + 1
			}
			first := order[p.PID] == 1
			mu.Unlock()
			if first || step > 0 {
				return asyncExit(0, "done"), nil
			}
			ws := p.Metadata[agentflow.WorkspaceMetadata]
			return asyncTool("write_file", map[string]string{"path": filepath.Join(ws, "b", "y.txt"), "content": "attempt " + p.Metadata[agentflow.AttemptMetadata] + "\n"}), nil
		},
	})
	spec := h.spec(0)
	spec.AllowFaults = true
	h.engine.Fault = &agentflow.Fault{Kind: agentflow.FaultKillAfterWrite, N: 1}
	summary := h.run(t, spec)
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	workers := h.children(t, summary.EntryPID)
	if len(workers) != 3 {
		t.Fatalf("workers %v", workers)
	}
	first, _ := h.k.Get(workers[0])
	killed, _ := h.k.Get(workers[1])
	if first.ExitStatus.Code != 0 || killed.ExitStatus.Code != 137 || !strings.Contains(killed.ExitStatus.Reason, "spawn #2, writer #1") {
		t.Fatalf("first %+v killed %+v", first.ExitStatus, killed.ExitStatus)
	}
	injected := events(t, h.k, agentflow.FaultInjectedEvent)
	if len(injected) != 1 || injected[0].ProcessID != workers[1] || injected[0].Data["spawn"] != "2" || injected[0].Data["writer"] != "1" {
		t.Fatalf("injected %+v", injected)
	}
	if got := h.read(t, "b/y.txt"); got != "attempt 2\n" {
		t.Fatalf("tree %q", got)
	}
}

func mapValues(m map[string]string) func(func(string) bool) {
	return func(yield func(string) bool) {
		for _, v := range m {
			if !yield(v) {
				return
			}
		}
	}
}

// S: the one agent is killed at its first step after a write and its
// restart policy recovers it from that step's checkpoint. The run ends
// well, the file the dead process wrote is kept, and the run's step pool
// spans both processes: exactly the steps the work takes are enough.
func TestFaultKillsSingleAgentRecoveredFromCheckpoint(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	calls := 0
	h := newAsyncHarness(t, scriptFactory{
		// One script across the process and its successor: write, write, exit.
		"solo": func(context.Context, kernel.Process, int) (runtime.GenerateAction, error) {
			mu.Lock()
			defer mu.Unlock()
			calls++
			switch calls {
			case 1:
				return asyncTool("write_file", map[string]string{"path": filepath.Join(dir, "one.txt"), "content": "1\n"}), nil
			case 2:
				return asyncTool("write_file", map[string]string{"path": filepath.Join(dir, "two.txt"), "content": "2\n"}), nil
			}
			return asyncExit(0, "migrated"), nil
		},
	})
	h.engine.Sleep = func(context.Context, time.Duration) {}
	spec := agentflow.WorkflowSpec{
		Name: "single", EntryAgent: "solo", AllowFaults: true, MaxRunSteps: 3,
		Agents: []agentflow.AgentSpec{{ID: "solo", SystemPrompt: "Migrate.", MaxSteps: 10,
			Mounts:       []capability.Mount{{Name: "workspace", HostPath: dir}},
			Capabilities: capability.Set{ReadPaths: []string{dir}, WritePaths: []string{dir}, Tools: []string{"write_file"}},
			Restart:      &supervisor.RestartPolicy{Max: 1, Backoff: "1ms"}}},
	}
	h.engine.Fault = &agentflow.Fault{Kind: agentflow.FaultKillAfterWrite, N: 1}
	summary := h.run(t, spec)
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	injected := events(t, h.k, agentflow.FaultInjectedEvent)
	restarts := events(t, h.k, agentflow.RestartEvent)
	if len(injected) != 1 || len(restarts) != 1 || restarts[0].Data["predecessor"] != injected[0].ProcessID {
		t.Fatalf("injected %+v restarts %+v", injected, restarts)
	}
	for _, name := range []string{"one.txt", "two.txt"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	successor, _ := h.k.Get(restarts[0].ProcessID)
	if successor.ExitStatus.Code != 0 || successor.Metadata["resumed_from"] != injected[0].ProcessID {
		t.Fatalf("successor %+v", successor)
	}
	// The successor's steps carry its predecessor's: a resumed run's pool
	// must count chain heads, not every process.
	usage, _ := agentflow.ProcessUsage(h.engine.Artifacts)
	if usage[successor.PID].Steps != 3 || usage[injected[0].ProcessID].Steps != 1 {
		t.Fatalf("usage %+v", usage)
	}
	started := events(t, h.k, agentflow.RunStartedEvent)
	if started[0].Data["fault"] != "kill_after_write:1" || started[0].Data["fault_target"] != "solo" {
		t.Fatalf("run.started %+v", started[0].Data)
	}
}

// A fault is refused unless the workflow allows faults; a workflow that
// allows them records "none" when none is armed.
func TestFaultNeedsAllowFaults(t *testing.T) {
	h := newAsyncHarness(t, scriptFactory{"supervisor": func(context.Context, kernel.Process, int) (runtime.GenerateAction, error) {
		return asyncExit(0, "done"), nil
	}})
	h.engine.Fault = &agentflow.Fault{Kind: agentflow.FaultKillAfterWrite, N: 1}
	if _, err := h.engine.Run(context.Background(), asyncSpec(2), agentflow.RunRequest{Goal: "g"}); !errors.Is(err, agentflow.ErrFaultSpec) {
		t.Fatalf("armed without allow_faults: %v", err)
	}
	h.engine.Fault = nil
	spec := asyncSpec(2)
	spec.AllowFaults = true
	h.run(t, spec)
	started := events(t, h.k, agentflow.RunStartedEvent)
	if len(started) != 1 || started[0].Data["fault"] != "none" || started[0].Data["fault_target"] != "supervisor" {
		t.Fatalf("run.started %+v", started)
	}
}
