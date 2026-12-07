package runtime_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// A run of a gpu_entry that declares a status file reads it, unless the run is a frozen probe arm's
// (Recall.NoPromptFraming) or the runtime's from before delegate_runs.
func TestTheEntrysStatusIsReadOnlyUnderDelegateRuns(t *testing.T) {
	for _, test := range []struct {
		name   string
		set    func(*runtime.AgentRuntime)
		status string
	}{
		{"delegate_runs", func(*runtime.AgentRuntime) {}, "killed"},
		{"a frozen arm", func(r *runtime.AgentRuntime) { r.Recall = runtime.RecallOff() }, ""},
		{"before delegate_runs", func(r *runtime.AgentRuntime) { r.NoDelegateRuns = true }, ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			f := newRecoveryFixture(t)
			trusted := t.TempDir()
			python := filepath.Join(trusted, "python")
			script := filepath.Join(trusted, "trainrun.py")
			if err := os.WriteFile(python, []byte("#!/bin/sh\nmkdir -p \"$3\"\nprintf '{\"status\": \"killed\"}' > \"$3/exit.json\"\nexit 9\n"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(script, []byte("# trainrun\n"), 0o644); err != nil {
				t.Fatal(err)
			}
			process, err := f.kernel.Spawn(kernel.ProcessSpec{
				Role:   "worker",
				Mounts: []capability.Mount{{Name: "workspace", HostPath: f.workspace}, {Name: "code", HostPath: trusted, ReadOnly: true}},
				CapabilitySet: capability.Set{Tools: []string{"run"}, ReadPaths: []string{f.workspace, trusted}, WritePaths: []string{f.workspace}, UnconfinedRun: true,
					GPUEntry: &capability.GPUEntry{Interpreter: python, Script: script,
						Status: &capability.EntryStatus{RunDirFlag: "--run-dir", File: "exit.json", Field: "status", Normal: []string{"ok"}}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			agent := f.runtime(steps(toolAction("run", map[string]string{"command": python + " " + script + " --run-dir " + f.workspace + "/runs/a"})))
			test.set(agent)
			var results []tools.Result
			if _, err := agent.RunWithOptions(context.Background(), process.PID, nil, runtime.RunOptions{
				ContinueOnToolError: true,
				OnToolResult:        func(result tools.Result) { results = append(results, result) },
			}); err != nil {
				t.Fatal(err)
			}
			if len(results) != 1 || results[0].Output["exit_code"] != "9" {
				t.Fatalf("results %+v", results)
			}
			got := ""
			if results[0].Entry != nil {
				got = results[0].Entry.Status
			}
			if got != test.status || results[0].Output["entry_status"] != test.status {
				t.Fatalf("entry %+v, entry_status %q, want %q", results[0].Entry, results[0].Output["entry_status"], test.status)
			}
		})
	}
}
