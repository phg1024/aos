package tools

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"

	"aos/internal/capability"
	"aos/internal/sandbox"
)

// Ch 14: trainrun kept the GPU budget in a file the agent could write, and agents
// booked to a file nobody read or appended a file to itself. Under a GPU-seconds
// budget aos keeps the account itself. A run that has the card is clamped to what
// is left, told what is left (advice only), and its exec time is what it charges;
// once less than a second is left it runs without the card, and an unconfined run
// is refused. A run without the card charges nothing.
func TestAGPUBudgetClampsTheRunAndWithholdsTheCardWhenSpent(t *testing.T) {
	// The caller's CUDA_VISIBLE_DEVICES, as inherited (a Ray job sets it for the whole job); the test never
	// sets it. aos replaces it only with a grant, and empties it only when it withholds a granted card; a run
	// with no card asked for gets the caller's value as it was. Withholding is the device confinement's.
	callers := "unset"
	if v, ok := os.LookupEnv("CUDA_VISIBLE_DEVICES"); ok {
		callers = v
	}
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	r.ResolveGPUs = func([]string) ([]string, error) { return []string{"/dev/nvidia0"}, nil }
	var policy sandbox.Policy
	r.Confine = func(ctx context.Context, p sandbox.Policy, dir, command string) (*exec.Cmd, error) {
		policy = p
		cmd := exec.CommandContext(ctx, "sh", "-c", command)
		cmd.Dir, cmd.Env = dir, p.Environment(os.Environ())
		return cmd, nil
	}
	dir := t.TempDir()
	run := func(set capability.Set, budget *GPUBudget, command, timeout string) (Result, error) {
		policy = sandbox.Policy{}
		set.Tools = []string{"run"}
		set.ReadPaths, set.WritePaths = []string{dir}, []string{dir}
		return r.Execute(Request{
			Tool: "run", Args: map[string]string{"command": command, "timeout": timeout}, PID: "pid-1",
			Mounts: []capability.Mount{{Name: "ws", HostPath: dir}}, CapabilitySet: set, GPUBudget: budget,
		})
	}
	card := capability.Set{AllowGPU: []string{"GPU-here"}}
	show := `printf '%s|%s|%s' "${CUDA_VISIBLE_DEVICES-unset}" "${AOS_GPU_SECONDS_LEFT-unset}" "$AOS_GPU_WITHHELD"`

	// Enough left: the card, the advice, and the exec time charged.
	result, err := run(card, &GPUBudget{Left: 100.7, Limit: 300, Owner: "supervisor (pid-1)"}, show+"; sleep 0.2", "30")
	if err != nil || result.Output["stdout"] != "GPU-here|100|" || result.Output["timeout_clamped"] != "" {
		t.Fatalf("with budget left: %+v, %v", result, err)
	}
	if result.Timing == nil || result.Timing.GPUMS != result.Timing.ExecMS || result.Timing.GPUMS < 200 {
		t.Fatalf("timing %+v", result.Timing)
	}
	if !strings.Contains(result.Output["gpu_budget"], "100s of the GPU budget of supervisor (pid-1) were left") {
		t.Fatalf("gpu_budget = %q", result.Output["gpu_budget"])
	}

	// Less left than the timeout: cut to it, and stopped there.
	result, err = run(card, &GPUBudget{Left: 1.5, Limit: 300, Owner: "supervisor (pid-1)"}, "sleep 5", "30")
	if err == nil || !strings.Contains(err.Error(), "timed out after 1s, what was left of the GPU budget of supervisor (pid-1) (asked for 30s)") {
		t.Fatalf("clamped: %v", err)
	}
	if result.Timing == nil || result.Timing.GPUMS < 900 || result.Timing.GPUMS > 4000 {
		t.Fatalf("clamped timing %+v", result.Timing)
	}

	// Spent: no card, the reason in the environment and the result, nothing charged.
	result, err = run(card, &GPUBudget{Left: 0.4, Limit: 300, Owner: "supervisor (pid-1)"}, show, "30")
	if err != nil || len(policy.Devices) != 0 || len(policy.VisibleGPUs) != 0 {
		t.Fatalf("spent: %+v, %+v, %v", result, policy, err)
	}
	want := "the GPU budget of supervisor (pid-1) is spent: 300 of 300s used"
	if result.Output["gpu"] != "ran without the card: "+want || result.Output["stdout"] != "|unset|"+want {
		t.Fatalf("spent: gpu %q, stdout %q", result.Output["gpu"], result.Output["stdout"])
	}
	if result.Timing == nil || result.Timing.GPUMS != 0 {
		t.Fatalf("spent timing %+v", result.Timing)
	}
	unconfined := card
	unconfined.UnconfinedRun = true
	if _, err := run(unconfined, &GPUBudget{Left: 0, Limit: 300, Owner: "run"}, "true", "30"); !errors.Is(err, ErrGPUBudgetSpent) {
		t.Fatalf("unconfined, spent: %v", err)
	}

	// No card asked for: the budget changes nothing, and nothing is charged.
	result, err = run(capability.Set{}, &GPUBudget{Left: 0, Limit: 300, Owner: "run"}, show, "30")
	if err != nil || result.Output["stdout"] != callers+"|unset|" || result.Output["gpu"] != "" || result.Timing.GPUMS != 0 {
		t.Fatalf("no card: %+v, %v", result, err)
	}
	// No budget: the card, no advice, and the time still recorded.
	result, err = run(card, nil, show, "30")
	if err != nil || result.Output["stdout"] != "GPU-here|unset|" || result.Output["gpu_budget"] != "" || result.Timing.GPUMS != result.Timing.ExecMS {
		t.Fatalf("no budget: %+v, %v", result, err)
	}
}
