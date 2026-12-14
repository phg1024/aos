//go:build unix

package agentflow_test

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/sandbox"
	"aos/internal/statedir"
	"aos/internal/tools"
)

// A stand-in card: allow_gpu resolves to a device file, and the sandbox is a
// plain shell with the policy's environment.
func fakeCard(rt *tools.Runtime) {
	rt.ResolveGPUs = func([]string) ([]string, error) { return []string{"/dev/null"}, nil }
	rt.Confine = func(ctx context.Context, p sandbox.Policy, dir, command string) (*exec.Cmd, error) {
		cmd := exec.CommandContext(ctx, "sh", "-c", command)
		cmd.Dir, cmd.Env = dir, p.Environment(os.Environ())
		return cmd, nil
	}
}

// runOutcomes is each run call's recorded outcome by pid, in order: its output,
// or its error.
func runOutcomes(t *testing.T, store *artifact.Store, pid string) []map[string]any {
	t.Helper()
	records, err := store.List()
	if err != nil {
		t.Fatal(err)
	}
	slices.SortFunc(records, func(a, b artifact.Artifact) int {
		if statedir.Newer(a.ID, b.ID) {
			return 1
		}
		return -1
	})
	var out []map[string]any
	for _, record := range records {
		if record.ProducerPID != pid || record.Metadata["tool"] != "run" || (record.Type != "tool_result" && record.Type != "tool_error") {
			continue
		}
		var payload map[string]any
		if err := store.ReadJSON(record.ID, &payload); err != nil {
			t.Fatal(err)
		}
		out = append(out, payload)
	}
	return out
}

func outputOf(outcome map[string]any) map[string]any {
	output, _ := outcome["output"].(map[string]any)
	return output
}

func gpuSpec(work string, budget capability.Budget) agentflow.WorkflowSpec {
	mounts := []capability.Mount{{Name: tools.WorkspaceMount, HostPath: work}}
	return agentflow.WorkflowSpec{
		Name: "gpu-budget", EntryAgent: "coordinator",
		Agents: []agentflow.AgentSpec{
			{ID: "coordinator", SystemPrompt: "Delegate.", AllowedAgents: []string{"trainer"}, Mounts: mounts,
				Capabilities: capability.Set{Tools: []string{"spawn_agent"}, ReadPaths: []string{work}, Budget: budget},
				Delegable:    capability.Set{Tools: []string{"run", "write_file"}, ReadPaths: []string{work}, WritePaths: []string{work}, AllowGPU: []string{"GPU-here"}}},
			{ID: "trainer", SystemPrompt: "Train.", MaxSteps: 8, Mounts: mounts,
				Capabilities: capability.Set{Tools: []string{"run", "write_file"}, ReadPaths: []string{work}, WritePaths: []string{work}, AllowGPU: []string{"GPU-here"}}},
		},
	}
}

// Ch 14 kept its GPU budget in files the agents could write. Under gpu_seconds aos
// keeps it: every run call that had the card is charged its exec time, to the
// process and to everyone it answers to; a run is cut to what is left; once less
// than a second is left, runs go without the card. A budget the coordinator holds
// binds what it delegates, and no file an agent writes enters into it.
func TestAGPUBudgetIsChargedAtExecTimeAndBindsTheTree(t *testing.T) {
	f := newEvidenceFixture(t)
	sleep := toolStep("run", map[string]string{"command": "sleep 0.8; echo ${AOS_GPU_SECONDS_LEFT-none}", "timeout": "30"})
	claim := toolStep("write_file", map[string]string{"path": filepath.Join(f.workspace, "gpu.jsonl"), "content": `{"gpu_seconds": 0}` + "\n"})
	engine := f.engine(scripts{
		"coordinator": {replies: []step{delegateStep("trainer"), finished}},
		"trainer":     {replies: []step{sleep, claim, sleep, sleep, finished}},
	})
	fakeCard(engine.Tools)
	spec := gpuSpec(f.workspace, capability.Budget{GPUSeconds: 2})
	if _, err := engine.Run(context.Background(), spec, agentflow.RunRequest{Goal: "train"}); err != nil {
		t.Fatal(err)
	}
	processes, err := f.kernel.Processes()
	if err != nil {
		t.Fatal(err)
	}
	pidOf := func(agent string) string {
		at := slices.IndexFunc(processes, func(p kernel.Process) bool { return p.Metadata["agent_id"] == agent })
		return processes[at].PID
	}
	trainer, coordinator := pidOf("trainer"), pidOf("coordinator")
	runs := runOutcomes(t, f.store, trainer)
	if len(runs) != 3 {
		t.Fatalf("runs %v", runs)
	}
	// The trainer's own budget, derived from the coordinator's, and the
	// coordinator's are the same: either may be the tightest.
	first, second, third := outputOf(runs[0]), outputOf(runs[1]), outputOf(runs[2])
	if first["stdout"] != "2\n" || !strings.HasPrefix(fmt.Sprint(first["gpu_budget"]), "2s of the GPU budget of ") {
		t.Fatalf("first: %v", first)
	}
	// 1.2 s left: the 30 s run is cut to 1 s, and its 0.8 s fit.
	if second["stdout"] != "1\n" || second["timeout"] != "1s" || second["timeout_clamped"] != "true" {
		t.Fatalf("second: %v", second)
	}
	if gpu := fmt.Sprint(third["gpu"]); !strings.HasPrefix(gpu, "ran without the card: the GPU budget of ") || !strings.Contains(gpu, " is spent") || third["stdout"] != "none\n" {
		t.Fatalf("third: %v", third)
	}
	gpu, err := agentflow.GPUSeconds(f.store)
	if err != nil {
		t.Fatal(err)
	}
	if gpu[trainer] < 1.6 || gpu[trainer] > 2 || gpu[coordinator] != 0 {
		t.Fatalf("charged %v", gpu)
	}
	// The trainer's account and its delegator's both hold it.
	usage, err := agentflow.ProcessUsage(f.store)
	if err != nil {
		t.Fatal(err)
	}
	if usage[trainer].GPUSeconds != gpu[trainer] || usage[coordinator].GPUSeconds != gpu[trainer] {
		t.Fatalf("usage %+v / %+v, charged %v", usage[trainer], usage[coordinator], gpu)
	}
}

// The run's own budget (aos run --gpu-budget) is recorded, binds every agent,
// and a record without gpu_budget is replayed without it.
func TestTheRunsGPUBudgetIsRecordedAndCanBeSwitchedOff(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		f := newEvidenceFixture(t)
		sleep := toolStep("run", map[string]string{"command": "sleep 0.3", "timeout": "30"})
		engine := f.engine(scripts{
			"coordinator": {replies: []step{delegateStep("trainer"), finished}},
			"trainer":     {replies: []step{sleep, sleep, finished}},
		})
		fakeCard(engine.Tools)
		engine.Budget = capability.Budget{GPUSeconds: 1}
		engine.NoGPUBudget = legacy
		if _, err := engine.Run(context.Background(), gpuSpec(f.workspace, capability.Budget{}), agentflow.RunRequest{Goal: "train"}); err != nil {
			t.Fatal(err)
		}
		events, err := f.kernel.Events()
		if err != nil {
			t.Fatal(err)
		}
		started := events[slices.IndexFunc(events, func(e kernel.Event) bool { return e.Type == "run.started" })].Data
		settings, err := agentflow.ParseRunStarted(started)
		if err != nil || settings.Budget.GPUSeconds != 1 {
			t.Fatalf("settings %+v, %v", settings.Budget, err)
		}
		if (started[agentflow.GPUBudgetField] == agentflow.GPUBudgetV1) == legacy {
			t.Fatalf("legacy %v: gpu_budget %q", legacy, started[agentflow.GPUBudgetField])
		}
		processes, _ := f.kernel.Processes()
		trainer := processes[slices.IndexFunc(processes, func(p kernel.Process) bool { return p.Metadata["agent_id"] == "trainer" })].PID
		runs := runOutcomes(t, f.store, trainer)
		second := outputOf(runs[1])
		withheld := strings.Contains(fmt.Sprint(second["gpu"]), "the GPU budget of run is spent")
		if withheld == legacy {
			t.Fatalf("legacy %v: second run %v", legacy, second)
		}
	}
}

// A recovered run goes on against what it had used (Ch 7): the run's account,
// and the trainer's, start from the outcome records' GPU seconds.
func TestRecoverDoesNotResetTheGPUBudget(t *testing.T) {
	f := newRecoverFixture(t)
	f.script = map[string]func(int, kernel.Process) runtime.GenerateAction{
		"solo": func(call int, _ kernel.Process) runtime.GenerateAction {
			switch call {
			case 2:
				return die
			case 4:
				return asyncExit(0, "done")
			}
			return asyncTool("run", map[string]string{"command": "sleep 0.8", "timeout": "30"})
		},
	}
	spec := f.soloSpec(10, 0)
	spec.Agents[0].Capabilities.Tools = []string{"run"}
	spec.Agents[0].Capabilities.AllowGPU = []string{"GPU-here"}
	start := f.engine(t)
	fakeCard(start.Tools)
	start.Budget.GPUSeconds = 2
	f.runUntilDeath(t, func() {
		summary, err := start.Run(context.Background(), spec, agentflow.RunRequest{Goal: "train"})
		t.Errorf("the run ended: %+v, %v", summary.ExitStatus, err)
	})
	f.reap(t)
	e := f.engine(t)
	fakeCard(e.Tools)
	plan, err := agentflow.PlanRecovery(e.Kernel, e.Artifacts, spec)
	if err != nil {
		t.Fatal(err)
	}
	if plan.Settings.Budget.GPUSeconds != 2 || plan.Used.GPUSeconds < 0.8 || plan.Used.GPUSeconds > 1.2 {
		t.Fatalf("plan: budget %+v, used %+v", plan.Settings.Budget, plan.Used)
	}
	e.Budget = plan.Settings.Budget
	summary, err := e.Recover(context.Background(), spec, plan)
	if err != nil {
		t.Fatal(err)
	}
	runs := runOutcomes(t, e.Artifacts, summary.EntryPID)
	if len(runs) == 0 {
		t.Fatal("no run after the recovery")
	}
	if got := fmt.Sprint(outputOf(runs[0])["gpu_budget"]); !strings.HasPrefix(got, "1s of the GPU budget of run were left") {
		t.Fatalf("after the recovery: %v", outputOf(runs[0]))
	}
}
