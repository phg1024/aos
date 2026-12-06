package runtime_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// A process whose set has gpu_requires_lease runs on its card only under its own
// lease on gpu:<UUID>, through the runtime's lease manager. The run here is
// unconfined, so the command can run without a card, and nothing could keep an
// unconfined command off the card: refused and logged with no lease, refused while
// another process holds it, refused when the lease ends before the run's timeout,
// and run once acquire_lease has it. (A confined run without a lease runs without
// the card instead: tools' TestGPULeaseGateOnRun.)
func TestGPURequiresLeaseGatesRunThroughTheLeaseManager(t *testing.T) {
	f := newFenceFixture(t)
	spawn := func() kernel.Process {
		process, err := f.kernel.Spawn(kernel.ProcessSpec{
			Role:   "trainer",
			Mounts: []capability.Mount{{Name: tools.WorkspaceMount, HostPath: f.workspace}},
			CapabilitySet: capability.Set{Tools: []string{"run", "acquire_lease", "release_lease"}, ReadPaths: []string{f.workspace}, WritePaths: []string{f.workspace},
				AllowGPU: []string{"GPU-test"}, GPURequiresLease: true, UnconfinedRun: true},
		})
		if err != nil {
			t.Fatal(err)
		}
		return process
	}
	marker := filepath.Join(f.workspace, "trained")
	train := func(timeout string) runtime.GenerateResult {
		return toolAction("run", map[string]string{"command": "touch " + marker, "timeout": timeout})
	}

	// No lease: refused before the command, and logged as a denial.
	first := spawn()
	result := f.run(t, first, train("30"))
	if errs := toolErrors(result); len(errs) != 1 || !strings.Contains(errs[0], `no live lease on gpu:GPU-test: this process holds none; for a run on the card, acquire_lease it first`) {
		t.Fatalf("no lease: %q", errs)
	}
	if _, err := os.Stat(marker); err == nil {
		t.Fatal("the command ran without a lease")
	}
	denied := f.events(t, "capability.denied")
	if len(denied) != 1 || denied[0].Data["capability"] != "gpu_requires_lease" || denied[0].ProcessID != first.PID {
		t.Fatalf("denials = %+v", denied)
	}

	// Another process holds the card.
	holder := spawn()
	if _, err := f.leases.Acquire("gpu:GPU-test", holder.PID, time.Hour); err != nil {
		t.Fatal(err)
	}
	result = f.run(t, spawn(), train("30"))
	if errs := toolErrors(result); len(errs) != 1 || !strings.Contains(errs[0], "is held by "+holder.PID) {
		t.Fatalf("another's lease: %q", errs)
	}
	if err := f.leases.Release("gpu:GPU-test", holder.PID); err != nil {
		t.Fatal(err)
	}

	// A lease shorter than the run, then one that outlasts it.
	second := spawn()
	result = f.run(t, second,
		toolAction("acquire_lease", map[string]string{"resource": "gpu:GPU-test", "ttl": "2m"}),
		train("5m"),
		train("60"),
	)
	errs := toolErrors(result)
	if len(errs) != 1 || !strings.Contains(errs[0], "less than the run's timeout of 5m0s") {
		t.Fatalf("a short lease: %q", errs)
	}
	if _, err := os.Stat(marker); err != nil {
		t.Fatalf("the run under a valid lease did not run: %v", err)
	}
}
