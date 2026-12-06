package tools

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
	"aos/internal/sandbox"
)

// leases is a fixed view of who holds which resource, and for how long.
type leases map[string]struct {
	owner string
	left  time.Duration
}

func (l leases) held(resource string) (string, time.Duration, error) {
	held := l[resource]
	return held.owner, held.left, nil
}

// The gate decision: with gpu_requires_lease and allow_gpu, each card needs a live
// lease of the process's own that outlasts the run. Without either, nothing is gated.
func TestGPULeaseGateDecision(t *testing.T) {
	gated := capability.Set{Tools: []string{"run"}, AllowGPU: []string{"GPU-a", "GPU-b"}, GPURequiresLease: true}
	both := leases{"gpu:GPU-a": {"pid-1", time.Hour}, "gpu:GPU-b": {"pid-1", time.Hour}}
	for _, test := range []struct {
		name    string
		set     capability.Set
		held    func(string) (string, time.Duration, error)
		timeout time.Duration
		wants   string
	}{
		{name: "flag off", set: capability.Set{Tools: []string{"run"}, AllowGPU: []string{"GPU-a"}}, timeout: time.Minute},
		{name: "flag off, no lease manager", set: capability.Set{Tools: []string{"run"}, AllowGPU: []string{"GPU-a"}}, held: nil, timeout: time.Minute},
		{name: "flag on, no GPU", set: capability.Set{Tools: []string{"run"}, GPURequiresLease: true}, timeout: time.Minute},
		{name: "valid leases", set: gated, held: both.held, timeout: time.Minute},
		{name: "a lease exactly as long as the run", set: gated, held: leases{"gpu:GPU-a": {"pid-1", time.Minute}, "gpu:GPU-b": {"pid-1", time.Minute}}.held, timeout: time.Minute},
		{name: "no lease manager", set: gated, timeout: time.Minute, wants: `no live lease on gpu:GPU-a: no lease manager can say who holds it`},
		{name: "no lease", set: gated, held: leases{}.held, timeout: time.Minute, wants: `no live lease on gpu:GPU-a: this process holds none; for a run on the card, acquire_lease it first`},
		{name: "one card leased", set: gated, held: leases{"gpu:GPU-a": {"pid-1", time.Hour}}.held, timeout: time.Minute, wants: `no live lease on gpu:GPU-b: this process holds none`},
		{name: "another process's lease", set: gated, held: leases{"gpu:GPU-a": {"pid-2", time.Hour}, "gpu:GPU-b": {"pid-1", time.Hour}}.held, timeout: time.Minute, wants: `no live lease on gpu:GPU-a: it is held by pid-2`},
		{name: "a lease ending before the run", set: gated, held: both.held, timeout: 2 * time.Hour, wants: "has 1h0m0s left, less than the run's timeout of 2h0m0s; acquire_lease it again with a longer ttl, or shorten the timeout"},
		{name: "a failing lookup", set: gated, held: func(string) (string, time.Duration, error) { return "", 0, errors.New("disk on fire") }, timeout: time.Minute, wants: "disk on fire"},
	} {
		t.Run(test.name, func(t *testing.T) {
			missing := gpuLeaseMissing(Request{PID: "pid-1", CapabilitySet: test.set, LeaseHeld: test.held}, test.timeout)
			if test.wants == "" {
				if missing != "" {
					t.Fatalf("withheld: %s", missing)
				}
				return
			}
			if !strings.Contains(missing, test.wants) {
				t.Fatalf("missing = %q, want %q", missing, test.wants)
			}
		})
	}
}

// p7: a lease-flagged role's cp after release_lease was refused, so its checkpoint
// was never copied or registered. The lease gates the device, not the run. Without a
// lease (or with one too short for the timeout) a confined run goes ahead with no
// device file, no visible GPU and the reason in its environment and its result; with
// one, it gets the card's device files. An unconfined run cannot be kept off the
// card, so it is still refused. The timeout the gate compares is the one the run will
// use, after the process's bound cuts it.
func TestGPULeaseGateOnRun(t *testing.T) {
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	r.ResolveGPUs = func(uuids []string) ([]string, error) {
		if len(uuids) != 1 || uuids[0] != "GPU-here" {
			t.Fatalf("resolved %v", uuids)
		}
		return []string{"/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0"}, nil
	}
	var policy sandbox.Policy
	r.Confine = func(ctx context.Context, p sandbox.Policy, dir, command string) (*exec.Cmd, error) {
		policy = p
		cmd := exec.CommandContext(ctx, "sh", "-c", command)
		cmd.Dir, cmd.Env = dir, p.Environment(os.Environ())
		return cmd, nil
	}
	dir := t.TempDir()
	run := func(set capability.Set, held func(string) (string, time.Duration, error), timeout string) (string, Result, error) {
		policy = sandbox.Policy{}
		marker := filepath.Join(t.TempDir(), "ran")
		set.Tools = []string{"run"}
		set.ReadPaths, set.WritePaths = []string{dir}, []string{dir}
		command := `touch ` + marker + `; printf '%s|%s|' "${CUDA_VISIBLE_DEVICES-unset}" "$AOS_GPU_WITHHELD"`
		result, err := r.Execute(Request{
			Tool: "run", Args: map[string]string{"command": command, "timeout": timeout}, PID: "pid-1",
			Mounts: []capability.Mount{{Name: "ws", HostPath: dir}}, CapabilitySet: set, LeaseHeld: held,
		})
		return marker, result, err
	}
	ran := func(marker string) bool {
		_, err := os.Stat(marker)
		return err == nil
	}
	gated := capability.Set{AllowGPU: []string{"GPU-here"}, GPURequiresLease: true}
	leased := leases{"gpu:GPU-here": {"pid-1", 5 * time.Minute}}.held
	without := func(name string, held func(string) (string, time.Duration, error), timeout, why string) {
		t.Helper()
		marker, result, err := run(gated, held, timeout)
		if err != nil || !ran(marker) || result.Output["exit_code"] != "0" {
			t.Fatalf("%s: not run: %v %+v", name, err, result)
		}
		if len(policy.Devices) != 0 || len(policy.VisibleGPUs) != 0 || !strings.Contains(policy.GPUWithheld, why) {
			t.Fatalf("%s: the card was not withheld: %+v", name, policy)
		}
		if got := result.Output["gpu"]; !strings.HasPrefix(got, "ran without the card: no live lease on gpu:GPU-here") || !strings.Contains(got, why) {
			t.Fatalf("%s: gpu = %q", name, got)
		}
		if !strings.HasPrefix(result.Output["stdout"], "|no live lease on gpu:GPU-here") {
			t.Fatalf("%s: the command's CUDA_VISIBLE_DEVICES|AOS_GPU_WITHHELD: %q", name, result.Output["stdout"])
		}
	}
	without("no lease", leases{}.held, "30", "this process holds none")
	without("another's lease", leases{"gpu:GPU-here": {"pid-2", time.Hour}}.held, "30", "held by pid-2")
	// Asked for 20m, cut to the default 10m bound, which is still past the lease.
	without("a lease shorter than the run", leased, "20m", "less than the run's timeout of 10m0s")

	// Asked for 20m, cut to the process's 4m bound, which the lease outlasts.
	bounded := gated
	bounded.MaxRunSeconds = 240
	if marker, result, err := run(bounded, leased, "20m"); err != nil || !ran(marker) || result.Output["timeout_clamped"] != "true" || len(policy.Devices) != 3 {
		t.Fatalf("a bounded run under a lease: ran %v, %+v, %+v, %v", ran(marker), result, policy, err)
	}
	marker, result, err := run(gated, leased, "30")
	if err != nil || !ran(marker) || result.Output["exit_code"] != "0" || result.Output["gpu"] != "" {
		t.Fatalf("a valid lease: ran %v, %+v, %v", ran(marker), result, err)
	}
	if !slices.Equal(policy.Devices, []string{"/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0"}) || !slices.Equal(policy.VisibleGPUs, []string{"GPU-here"}) || policy.GPUWithheld != "" {
		t.Fatalf("a valid lease: the card was not granted: %+v", policy)
	}
	if result.Output["stdout"] != "GPU-here||" {
		t.Fatalf("a valid lease: CUDA_VISIBLE_DEVICES|AOS_GPU_WITHHELD = %q", result.Output["stdout"])
	}
	// Unconfined, nothing would keep the command off the card: refused, not run.
	unconfined := gated
	unconfined.UnconfinedRun = true
	if marker, _, err := run(unconfined, leases{}.held, "30"); !errors.Is(err, ErrGPULeaseRequired) || !strings.Contains(err.Error(), "cannot be kept off the card") || ran(marker) {
		t.Fatalf("unconfined without a lease: ran %v, %v", ran(marker), err)
	}
	if marker, _, err := run(unconfined, leased, "30"); err != nil || !ran(marker) {
		t.Fatalf("unconfined with a lease: ran %v, %v", ran(marker), err)
	}
	// Without the flag nothing asks for a lease.
	open := gated
	open.GPURequiresLease = false
	if marker, result, err := run(open, nil, "30"); err != nil || !ran(marker) || len(policy.Devices) != 3 || result.Output["gpu"] != "" {
		t.Fatalf("flag off: ran %v, %+v, %v", ran(marker), policy, err)
	}
}

// The same, through the real OS sandbox: a lease-flagged process without its lease
// runs a CPU command, confined, with a card it could not resolve here (no lease, so
// it is never looked up).
func TestGPUWithheldRunsInTheSandbox(t *testing.T) {
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	dir := t.TempDir()
	set := capability.Set{Tools: []string{"run"}, ReadPaths: []string{dir}, WritePaths: []string{dir},
		AllowGPU: []string{"GPU-not-on-this-machine"}, GPURequiresLease: true}
	result, err := r.Execute(Request{
		Tool: "run", Args: map[string]string{"command": "cp /dev/null copied && ls copied", "timeout": "30"}, PID: "pid-1",
		Mounts: []capability.Mount{{Name: "ws", HostPath: dir}}, CapabilitySet: set, LeaseHeld: leases{}.held,
	})
	if errors.Is(err, ErrRunUnconfined) {
		t.Skipf("no OS sandbox here: %v", err)
	}
	if err != nil || result.Output["exit_code"] != "0" || result.Output["confinement"] != "sandbox" ||
		!strings.HasPrefix(result.Output["gpu"], "ran without the card: no live lease on gpu:GPU-not-on-this-machine") {
		t.Fatalf("%v %+v", err, result)
	}
}
