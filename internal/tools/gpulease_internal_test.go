package tools

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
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
		{name: "no lease manager", set: gated, timeout: time.Minute, wants: `no lease manager can say who holds "gpu:GPU-a"`},
		{name: "no lease", set: gated, held: leases{}.held, timeout: time.Minute, wants: `holds no lease on "gpu:GPU-a"; acquire_lease it first`},
		{name: "one card leased", set: gated, held: leases{"gpu:GPU-a": {"pid-1", time.Hour}}.held, timeout: time.Minute, wants: `holds no lease on "gpu:GPU-b"`},
		{name: "another process's lease", set: gated, held: leases{"gpu:GPU-a": {"pid-2", time.Hour}, "gpu:GPU-b": {"pid-1", time.Hour}}.held, timeout: time.Minute, wants: `"gpu:GPU-a" is held by pid-2`},
		{name: "a lease ending before the run", set: gated, held: both.held, timeout: 2 * time.Hour, wants: "has 1h0m0s left, less than the run's timeout of 2h0m0s; acquire_lease it again with a longer ttl, or shorten the timeout"},
		{name: "a failing lookup", set: gated, held: func(string) (string, time.Duration, error) { return "", 0, errors.New("disk on fire") }, timeout: time.Minute, wants: "disk on fire"},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := gpuLeaseDenied(Request{PID: "pid-1", CapabilitySet: test.set, LeaseHeld: test.held}, test.timeout)
			if test.wants == "" {
				if err != nil {
					t.Fatalf("refused: %v", err)
				}
				return
			}
			if !errors.Is(err, ErrGPULeaseRequired) || !strings.Contains(err.Error(), test.wants) {
				t.Fatalf("err = %v, want %q", err, test.wants)
			}
		})
	}
}

// A gated run without its lease never starts its command. With the lease it goes on:
// unconfined, its command runs; confined, it reaches the cards, which on a machine
// without them (macOS) refuses it as before. The timeout the gate compares is the
// one the run will use, after the process's bound cuts it.
func TestGPULeaseGateOnRun(t *testing.T) {
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	dir := t.TempDir()
	run := func(set capability.Set, held func(string) (string, time.Duration, error), timeout string) (string, Result, error) {
		marker := filepath.Join(t.TempDir(), "ran")
		set.Tools = []string{"run"}
		set.ReadPaths, set.WritePaths = []string{dir}, []string{dir}
		result, err := r.Execute(Request{
			Tool: "run", Args: map[string]string{"command": "touch " + marker, "timeout": timeout}, PID: "pid-1",
			Mounts: []capability.Mount{{Name: "ws", HostPath: dir}}, CapabilitySet: set, LeaseHeld: held,
		})
		return marker, result, err
	}
	ran := func(marker string) bool {
		_, err := os.Stat(marker)
		return err == nil
	}
	gated := capability.Set{AllowGPU: []string{"GPU-not-here"}, GPURequiresLease: true, UnconfinedRun: true}
	leased := leases{"gpu:GPU-not-here": {"pid-1", 5 * time.Minute}}.held

	if marker, _, err := run(gated, leases{}.held, "30"); !errors.Is(err, ErrGPULeaseRequired) || ran(marker) {
		t.Fatalf("no lease: ran %v, %v", ran(marker), err)
	}
	if marker, _, err := run(gated, leases{"gpu:GPU-not-here": {"pid-2", time.Hour}}.held, "30"); !errors.Is(err, ErrGPULeaseRequired) || ran(marker) {
		t.Fatalf("another's lease: ran %v, %v", ran(marker), err)
	}
	// Asked for 20m, cut to the default 10m bound, which is still past the lease.
	if marker, _, err := run(gated, leased, "20m"); !errors.Is(err, ErrGPULeaseRequired) || !strings.Contains(err.Error(), "timeout of 10m0s") || ran(marker) {
		t.Fatalf("a lease shorter than the run: ran %v, %v", ran(marker), err)
	}
	// Asked for 20m, cut to the process's 4m bound, which the lease outlasts.
	bounded := gated
	bounded.MaxRunSeconds = 240
	if marker, result, err := run(bounded, leased, "20m"); err != nil || !ran(marker) || result.Output["timeout_clamped"] != "true" {
		t.Fatalf("a bounded run under a lease: ran %v, %+v, %v", ran(marker), result, err)
	}
	if marker, result, err := run(gated, leased, "30"); err != nil || !ran(marker) || result.Output["exit_code"] != "0" {
		t.Fatalf("a valid lease: ran %v, %+v, %v", ran(marker), result, err)
	}
	// Confined, the gate passes and the run reaches the cards.
	confined := gated
	confined.UnconfinedRun = false
	if marker, _, err := run(confined, leased, "30"); errors.Is(err, ErrGPULeaseRequired) || ran(marker) {
		t.Fatalf("confined with a lease: ran %v, %v", ran(marker), err)
	}
	// Without the flag nothing asks for a lease.
	open := gated
	open.GPURequiresLease = false
	if marker, _, err := run(open, nil, "30"); err != nil || !ran(marker) {
		t.Fatalf("flag off: ran %v, %v", ran(marker), err)
	}
}
