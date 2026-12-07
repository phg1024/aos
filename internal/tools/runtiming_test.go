package tools

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
)

// A run result records where its time went, apart from the output the
// agent sees; so does a run cut off by its timeout or its caller.
func TestRunRecordsItsTiming(t *testing.T) {
	root, _ := filepath.EvalSymlinks(t.TempDir())
	ws := filepath.Join(root, "ws")
	os.MkdirAll(ws, 0o755)
	runtime := NewRuntime()
	request := func(command, timeout string) Request {
		return Request{Tool: "run", Args: map[string]string{"command": command, "timeout": timeout},
			Mounts:        []capability.Mount{{Name: WorkspaceMount, HostPath: ws}, {Name: "root", HostPath: "/"}},
			CapabilitySet: capability.Set{Tools: []string{"run"}, ReadPaths: []string{"/"}, WritePaths: []string{"/"}, UnconfinedRun: true}}
	}
	check := func(what string, timing *RunTiming, before time.Time, minExec time.Duration, wall time.Duration) {
		t.Helper()
		if timing == nil {
			t.Fatalf("%s: no timing", what)
		}
		if timing.StartedAt.Before(before.Add(-time.Millisecond)) || timing.StartedAt.Location() != time.UTC {
			t.Errorf("%s: started at %v, the call began at %v", what, timing.StartedAt, before)
		}
		if timing.ExecMS < minExec.Milliseconds() || timing.SetupMS < 0 || timing.FinishMS < 0 {
			t.Errorf("%s: timing %+v, the command takes at least %v", what, timing, minExec)
		}
		if total := timing.SetupMS + timing.ExecMS + timing.FinishMS; total > wall.Milliseconds()+1 {
			t.Errorf("%s: setup+exec+finish %d ms over the call's %v", what, total, wall)
		}
	}

	before := time.Now()
	result, err := runtime.Execute(request("sleep 0.2; echo hi", "30s"))
	wall := time.Since(before)
	if err != nil || result.Output["stdout"] != "hi\n" {
		t.Fatalf("run = %+v, %v", result, err)
	}
	check("finished", result.Timing, before, 200*time.Millisecond, wall)
	for key, value := range result.Output {
		if strings.Contains(key, "ms") || strings.Contains(value, "setup") {
			t.Fatalf("timing leaked into the output the agent sees: %v", result.Output)
		}
	}

	before = time.Now()
	result, err = runtime.Execute(request("sleep 30", "300ms"))
	wall = time.Since(before)
	if err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Fatalf("timed out: %v", err)
	}
	// The timeout runs from before the command starts.
	check("timed out", result.Timing, before, 250*time.Millisecond, wall)

	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	before = time.Now()
	result, err = runtime.ExecuteContext(ctx, request("sleep 30", "60s"))
	wall = time.Since(before)
	if !errors.Is(err, ErrToolCancelled) {
		t.Fatalf("cancelled: %v", err)
	}
	check("cancelled", result.Timing, before, 250*time.Millisecond, wall)

	// Other tools have none.
	if result, err := runtime.Execute(Request{Tool: "list_dir", Args: map[string]string{"path": ws},
		Mounts: []capability.Mount{{Name: "root", HostPath: "/"}}, CapabilitySet: capability.Set{Tools: []string{"list_dir"}, ReadPaths: []string{"/"}}}); err != nil || result.Timing != nil {
		t.Fatalf("list_dir: %+v, %v", result.Timing, err)
	}
}
