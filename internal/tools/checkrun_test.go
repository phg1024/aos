package tools_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"aos/internal/capability"
	"aos/internal/sandbox"
	"aos/internal/tools"
)

// CheckRun answers as a run would, without running one or making a scratch
// directory: ErrRunUnconfined with the sandbox's reason, nil when the policy
// can be confined, nil with unconfined_run.
func TestCheckRunAnswersAsARunWouldWithoutRunning(t *testing.T) {
	rt := tools.NewRuntime()
	rt.ScratchRoot = t.TempDir()
	built := 0
	rt.Confine = func(ctx context.Context, p sandbox.Policy, dir, command string) (*exec.Cmd, error) {
		built++
		if len(p.ReadOnly) > 0 {
			return nil, fmt.Errorf("%w: %s cannot be kept read-only", sandbox.ErrUnavailable, p.ReadOnly[0])
		}
		return exec.CommandContext(ctx, "false"), nil
	}
	mount := t.TempDir()
	req := tools.Request{Tool: "run", PID: "p-1",
		Mounts:        []capability.Mount{{Name: "m", HostPath: mount, ReadOnly: true}},
		CapabilitySet: capability.Set{Tools: []string{"run"}, ReadPaths: []string{mount}}}
	err := rt.CheckRun(context.Background(), req)
	if !errors.Is(err, tools.ErrRunUnconfined) || !strings.Contains(err.Error(), mount+" cannot be kept read-only") {
		t.Fatalf("got %v, want ErrRunUnconfined with the sandbox's reason", err)
	}
	if entries, _ := os.ReadDir(rt.ScratchRoot); len(entries) != 0 {
		t.Errorf("a scratch directory was made: %v", entries)
	}
	writable := req
	writable.Mounts = []capability.Mount{{Name: "m", HostPath: mount}}
	if err := rt.CheckRun(context.Background(), writable); err != nil {
		t.Errorf("a policy the sandbox takes: %v", err)
	}
	unconfined := req
	unconfined.CapabilitySet.UnconfinedRun = true
	before := built
	if err := rt.CheckRun(context.Background(), unconfined); err != nil || built != before {
		t.Errorf("unconfined_run: %v, sandbox asked %d times", err, built-before)
	}
}
