package agentflow_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/kernel"
	"aos/internal/lease"
	"aos/internal/runtime"
)

// The Chapter 16 driver's workflows (bench/ch16-migration/driver), rendered
// by its make_workflow.py into testdata with fixed roots; the driver's own
// tests keep testdata equal to a fresh render.
const (
	ch16Testdata = "../../bench/ch16-migration/driver/testdata"
	ch16Trial    = "/srv/ch16/trials/t1"
	ch16Goroot   = "/srv/go/go1.26.3"
)

func TestCh16DriverWorkflowsValidate(t *testing.T) {
	files, err := filepath.Glob(filepath.Join(ch16Testdata, "*.json"))
	if err != nil || len(files) != 6 {
		t.Fatalf("%v %v", files, err)
	}
	for _, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var spec agentflow.WorkflowSpec
		if err := json.Unmarshal(data, &spec); err != nil {
			t.Fatalf("%s: %v", file, err)
		}
		if err := spec.Validate(); err != nil {
			t.Errorf("%s: %v", file, err)
		}
		if !spec.AllowFaults || spec.MaxRunSteps != 150 {
			t.Errorf("%s: allow_faults %v, max_run_steps %d", file, spec.AllowFaults, spec.MaxRunSteps)
		}
		for _, agent := range spec.Agents {
			if agent.Reasoning == nil || agent.Reasoning.BudgetTokens != 2048 {
				t.Errorf("%s: agent %s reasoning %+v", file, agent.ID, agent.Reasoning)
			}
		}
	}
}

// ch16Trial lays out a trial as the driver does, in a temporary directory,
// and loads name's workflow with its roots moved there. The toolchain is a
// fake: go and ch16gate are scripts that log their arguments and succeed.
func ch16Workflow(t *testing.T, name string) (agentflow.WorkflowSpec, string) {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	trial, goroot := filepath.Join(dir, "trial"), filepath.Join(dir, "go")
	data, err := os.ReadFile(filepath.Join(ch16Testdata, name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	data = []byte(strings.ReplaceAll(strings.ReplaceAll(string(data), ch16Trial, trial), ch16Goroot, goroot))
	var spec agentflow.WorkflowSpec
	if err := json.Unmarshal(data, &spec); err != nil {
		t.Fatal(err)
	}
	contract, err := os.ReadFile("../../bench/ch16-migration/fixture/fleet-dev/CONTRACT.json")
	if err != nil {
		t.Fatal(err)
	}
	var c struct{ Allowed []string }
	if err := json.Unmarshal(contract, &c); err != nil {
		t.Fatal(err)
	}
	for _, tree := range []string{"workspace", "tree"} {
		for _, rel := range append([]string{"rpc"}, c.Allowed...) {
			os.MkdirAll(filepath.Join(trial, tree, rel), 0o755)
			os.WriteFile(filepath.Join(trial, tree, rel, "a.go"), []byte("package x\n"), 0o644)
		}
	}
	for _, sub := range []string{"graph", "goconfig", "bin", "state"} {
		os.MkdirAll(filepath.Join(trial, sub), 0o755)
	}
	os.MkdirAll(filepath.Join(goroot, "bin"), 0o755)
	script := "#!/bin/sh\necho \"$0 $*\" >> \"$TMPDIR/calls\"; echo ok\n"
	os.WriteFile(filepath.Join(goroot, "bin", "go"), []byte(script), 0o755)
	os.WriteFile(filepath.Join(trial, "bin", "ch16gate"), []byte(script), 0o755)
	t.Setenv("PATH", filepath.Join(goroot, "bin")+":"+os.Getenv("PATH"))
	return spec, trial
}

// Arm S's grants as rendered: the migrator writes in the allowed packages
// of its workspace, not elsewhere in it, and runs the check.
func TestCh16ArmSGrants(t *testing.T) {
	var trial string
	h := newAsyncHarness(t, scriptFactory{
		"migrator": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			ws := filepath.Join(trial, "workspace")
			switch step {
			case 0:
				return asyncTool("write_file", map[string]string{"path": filepath.Join(ws, "orders", "a.go"), "content": "package orders\n"}), nil
			case 1:
				return asyncTool("write_file", map[string]string{"path": filepath.Join(ws, "rpc", "a.go"), "content": "package rpc\n"}), nil
			case 2:
				return asyncTool("run", map[string]string{"command": "cd " + ws + " && " + filepath.Join(trial, "bin", "ch16gate") + " visible && go build ./..."}), nil
			}
			return asyncExit(0, "migrated"), nil
		},
	})
	spec, dir := ch16Workflow(t, "fleet-dev-S")
	trial = dir
	summary := h.run(t, spec)
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	if got, _ := os.ReadFile(filepath.Join(trial, "workspace", "orders", "a.go")); string(got) != "package orders\n" {
		t.Fatalf("orders %q", got)
	}
	if got, _ := os.ReadFile(filepath.Join(trial, "workspace", "rpc", "a.go")); string(got) != "package x\n" {
		t.Fatalf("rpc written: %q", got)
	}
	denied := h.traced("tool_error")
	if len(denied) != 1 || !strings.Contains(denied[0].Detail, "rpc") {
		t.Fatalf("tool errors %+v", denied)
	}
	runs := h.traced("tool_result")
	found := false
	for _, r := range runs {
		if strings.HasPrefix(r.Detail, "run ") && strings.Contains(r.Detail, "confinement=sandbox") && strings.Contains(r.Detail, "exit_code=0") {
			found = true
		}
	}
	if !found {
		t.Fatalf("the check and go did not run: %+v", runs)
	}
}

// Arm F3's grants as rendered: the supervisor spawns a worker on orders;
// the worker writes in its copy and runs the check there; its patch
// integrates (go build) and verify runs the check on the integrated tree.
func TestCh16ArmFGrants(t *testing.T) {
	var trial string
	var h *asyncHarness
	h = newAsyncHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0:
				return asyncTool("read_file", map[string]string{"path": filepath.Join(trial, "tree", "orders", "a.go")}), nil
			case 1:
				return spawnWorker("orders", "orders", true), nil
			case 2:
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(h.children(t, p.PID), ",")}), nil
			case 3:
				items, _ := h.engine.Artifacts.List()
				var patches []string
				for _, item := range items {
					if item.Type == agentflow.PatchArtifact {
						patches = append(patches, item.ID)
					}
				}
				return asyncTool(agentflow.IntegrateTool, map[string]string{"patches": strings.Join(patches, ",")}), nil
			case 4:
				return asyncTool(agentflow.VerifyTool, nil), nil
			}
			return asyncExit(0, "integrated"), nil
		},
		"worker": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			ws := p.Metadata[agentflow.WorkspaceMetadata]
			switch step {
			case 0:
				return asyncTool("write_file", map[string]string{"path": filepath.Join(ws, "orders", "a.go"), "content": "package orders\n"}), nil
			case 1:
				return asyncTool("run", map[string]string{"command": "cd " + ws + " && " + filepath.Join(trial, "bin", "ch16gate") + " visible"}), nil
			}
			return asyncExit(0, "migrated"), nil
		},
	})
	spec, dir := ch16Workflow(t, "fleet-dev-F3")
	trial = dir
	leases, err := lease.New(filepath.Join(trial, "state", "leases"), h.k)
	if err != nil {
		t.Fatal(err)
	}
	h.engine.Leases = leases
	summary := h.run(t, spec)
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	if denied := h.traced("tool_error"); len(denied) != 0 {
		t.Fatalf("tool errors %+v", denied)
	}
	if got, _ := os.ReadFile(filepath.Join(trial, "tree", "orders", "a.go")); string(got) != "package orders\n" {
		t.Fatalf("integrated tree %q", got)
	}
	integrated := (&workerHarness{asyncHarness: h}).toolResults(agentflow.IntegrateTool)
	if len(integrated) != 1 || !strings.Contains(integrated[0].Detail, "applied=") {
		t.Fatalf("integrate %+v", integrated)
	}
	verified := (&workerHarness{asyncHarness: h}).toolResults(agentflow.VerifyTool)
	if len(verified) != 1 || !strings.Contains(verified[0].Detail, "exit_code=0") {
		t.Fatalf("verify %+v", verified)
	}
}
