package agentflow_test

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/lease"
	"aos/internal/runtime"
)

type workerHarness struct {
	*asyncHarness
	tree, root string
}

func newWorkerHarness(t *testing.T, scripts scriptFactory) *workerHarness {
	t.Helper()
	h := &workerHarness{asyncHarness: newAsyncHarness(t, scripts)}
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	h.tree, h.root = filepath.Join(dir, "tree"), filepath.Join(dir, "workers")
	for rel, body := range map[string]string{"a/x.txt": "x0\n", "b/y.txt": "y0\n", "shared/z.txt": "z0\n"} {
		path := filepath.Join(h.tree, rel)
		os.MkdirAll(filepath.Dir(path), 0o755)
		os.WriteFile(path, []byte(body), 0o644)
	}
	leases, err := lease.New(filepath.Join(dir, "leases"), h.k)
	if err != nil {
		t.Fatal(err)
	}
	h.engine.Leases = leases
	return h
}

// spec: a supervisor that may grant a/ and b/ of the tree (not shared/)
// to workers, which write files; integration builds with a check that
// fails while a/broken exists.
func (h *workerHarness) spec(maxParallel int) agentflow.WorkflowSpec {
	treeMount := []capability.Mount{{Name: "tree", HostPath: h.tree}}
	tools := []string{"spawn_agent", agentflow.IntegrateTool, agentflow.VerifyTool}
	if maxParallel > 0 {
		tools = append(tools, agentflow.AwaitAgentsTool)
	}
	return agentflow.WorkflowSpec{
		Name: "workers", EntryAgent: "supervisor", MaxParallel: maxParallel,
		Agents: []agentflow.AgentSpec{
			{ID: "supervisor", SystemPrompt: "Supervise.", AllowedAgents: []string{"worker"}, MaxSteps: 30, Mounts: treeMount,
				Capabilities: capability.Set{ReadPaths: []string{h.tree}, Tools: tools},
				Delegable:    capability.Set{ReadPaths: []string{h.tree}, WritePaths: []string{filepath.Join(h.tree, "a"), filepath.Join(h.tree, "b")}, Tools: []string{"write_file", "read_file"}}},
			{ID: "worker", SystemPrompt: "Work.", MaxSteps: 5, Capabilities: capability.Set{Tools: []string{"write_file", "read_file"}}},
		},
		Workers: &agentflow.WorkersSpec{Agent: "worker", CopyFrom: h.tree, Root: h.root},
		Integration: &agentflow.IntegrationSpec{Tree: h.tree, Build: "test ! -f a/broken", Check: "cat a/x.txt b/y.txt",
			Capabilities: capability.Set{ReadPaths: []string{h.tree}, WritePaths: []string{h.tree}, Tools: []string{"run"}}, Mounts: treeMount, TimeoutSeconds: 30},
	}
}

func spawnWorker(paths, assignment string, async bool) runtime.GenerateAction {
	args := map[string]string{"agent_id": "worker", "goal": "migrate " + paths, "write_paths": paths}
	if assignment != "" {
		args["assignment"] = assignment
	}
	if async {
		args["async"] = "true"
	}
	return asyncTool("spawn_agent", args)
}

// writes makes a worker write each file (relative to its copy) in turn,
// then exit.
func writes(files map[string]map[string]string) stepFunc {
	return func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
		mine := files[p.Metadata[agentflow.AssignmentMetadata]]
		var names []string
		for name := range mine {
			names = append(names, name)
		}
		sort.Strings(names)
		if step < len(names) {
			return asyncTool("write_file", map[string]string{"path": filepath.Join(p.Metadata[agentflow.WorkspaceMetadata], names[step]), "content": mine[names[step]]}), nil
		}
		return asyncExit(0, "migrated"), nil
	}
}

// patches are the patch artifacts so far, by assignment and attempt.
func (h *workerHarness) patches(t *testing.T) map[string]string {
	items, err := h.engine.Artifacts.List()
	if err != nil {
		t.Error(err)
	}
	out := map[string]string{}
	for _, item := range items {
		if item.Type == agentflow.PatchArtifact {
			out[item.Metadata["assignment"]+"#"+item.Metadata["attempt"]] = item.ID
		}
	}
	return out
}

func (h *workerHarness) read(t *testing.T, rel string) string {
	data, err := os.ReadFile(filepath.Join(h.tree, rel))
	if os.IsNotExist(err) {
		return "<absent>"
	}
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func (h *workerHarness) toolResults(name string) []agentflow.TraceEvent {
	var out []agentflow.TraceEvent
	for _, event := range h.traced("tool_result") {
		if strings.HasPrefix(event.Detail, name+" ") {
			out = append(out, event)
		}
	}
	return out
}

func accepted(t *testing.T, k *kernel.Kernel) []string {
	events, err := k.Events()
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, event := range events {
		if event.Type == agentflow.PatchAcceptedEvent {
			out = append(out, event.Data["assignment"])
		}
	}
	return out
}

// Two async workers migrate a/ and b/ in their own copies; their patches
// integrate, the tree passes its check, and their leases end with them.
// A write outside its grant is refused in the worker's copy.
func TestWorkersPatchIntegrateVerify(t *testing.T) {
	var h *workerHarness
	h = newWorkerHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0:
				return spawnWorker("a", "A", true), nil
			case 1:
				return spawnWorker("b", "B", true), nil
			case 2:
				return asyncTool(agentflow.AwaitAgentsTool, map[string]string{"pids": strings.Join(h.children(t, p.PID), ",")}), nil
			case 3:
				ps := h.patches(t)
				return asyncTool(agentflow.IntegrateTool, map[string]string{"patches": ps["A#1"] + "," + ps["B#1"]}), nil
			case 4:
				return asyncTool(agentflow.VerifyTool, nil), nil
			}
			return asyncExit(0, "integrated"), nil
		},
		"worker": writes(map[string]map[string]string{
			"A": {"a/x.txt": "x1\n"},
			"B": {"b/y.txt": "y1\n", "shared/z.txt": "taken\n"},
		}),
	})
	summary := h.run(t, h.spec(2))
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	if got := h.read(t, "a/x.txt") + h.read(t, "b/y.txt") + h.read(t, "shared/z.txt"); got != "x1\ny1\nz0\n" {
		t.Fatalf("tree %q", got)
	}
	denied := h.traced("tool_error")
	if len(denied) != 1 || !strings.Contains(denied[0].Detail, "B-1/sh") || !strings.Contains(denied[0].Detail, "path access denied") {
		t.Fatalf("tool errors %+v", denied)
	}
	integrated := h.toolResults(agentflow.IntegrateTool)
	if len(integrated) != 1 || !strings.Contains(integrated[0].Detail, "applied=") {
		t.Fatalf("integrate %+v", integrated)
	}
	verified := h.toolResults(agentflow.VerifyTool)
	if len(verified) != 1 || !strings.Contains(verified[0].Detail, "exit_code=0") {
		t.Fatalf("verify %+v", verified)
	}
	if got := accepted(t, h.k); !slices.Equal(got, []string{"A", "B"}) {
		t.Fatalf("accepted %v", got)
	}
	leases, _ := h.engine.Leases.List()
	if len(leases) != 0 {
		t.Fatalf("leases outlived their workers: %+v", leases)
	}
	// Each worker ran in its own copy, with its patch on its run.
	for _, run := range summary.AgentRuns[0].Children {
		child, _ := h.k.Get(run.PID)
		if run.PatchID == "" || !strings.HasPrefix(child.Metadata[agentflow.WorkspaceMetadata], h.root) {
			t.Errorf("%s: patch %q workspace %q", run.PID, run.PatchID, child.Metadata[agentflow.WorkspaceMetadata])
		}
	}
}

// Integration applies file by file only over the patch's base, backs out
// a patch whose build fails, and accepts an assignment once.
func TestIntegrateConflictSemanticAndAcceptedOnce(t *testing.T) {
	var h *workerHarness
	h = newWorkerHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, _ kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0:
				return spawnWorker("a", "A", false), nil
			case 1:
				return spawnWorker("a", "A2", false), nil
			case 2:
				return spawnWorker("a", "broken", false), nil
			case 3:
				ps := h.patches(t)
				return asyncTool(agentflow.IntegrateTool, map[string]string{"patches": strings.Join([]string{ps["A#1"], ps["A2#1"], ps["broken#1"], ps["A#1"]}, ",")}), nil
			case 4:
				return spawnWorker("a", "A", false), nil
			}
			return asyncExit(0, "done"), nil
		},
		"worker": writes(map[string]map[string]string{
			"A":      {"a/x.txt": "x1\n"},
			"A2":     {"a/x.txt": "x2\n"},
			"broken": {"a/broken": "!\n", "a/new.txt": "n\n"},
		}),
	})
	summary := h.run(t, h.spec(0))
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	ps := h.patches(t)
	integrated := h.toolResults(agentflow.IntegrateTool)
	if len(integrated) != 1 {
		t.Fatalf("integrate %+v", integrated)
	}
	var report agentflow.MergeReport
	items, _ := h.engine.Artifacts.List()
	for _, item := range items {
		if item.Type == agentflow.MergeReportArtifact {
			if err := h.engine.Artifacts.ReadJSON(item.ID, &report); err != nil {
				t.Fatal(err)
			}
		}
	}
	var outcomes []string
	for _, entry := range report.Entries {
		outcomes = append(outcomes, entry.Outcome)
	}
	want := []string{agentflow.MergeApplied, agentflow.MergeConflict, agentflow.MergeSemantic, agentflow.MergeRefused}
	if !slices.Equal(outcomes, want) {
		t.Fatalf("outcomes %v, want %v (%+v)", outcomes, want, report.Entries)
	}
	if c := report.Entries[1]; !slices.Equal(c.Conflicts, []string{"a/x.txt"}) || c.Patch != ps["A2#1"] {
		t.Errorf("conflict %+v", c)
	}
	if r := report.Entries[3]; !strings.Contains(r.Reason, "already accepted") {
		t.Errorf("refusal %+v", r)
	}
	// The broken patch was backed out whole: neither of its files stayed.
	if got := h.read(t, "a/x.txt") + h.read(t, "a/broken") + h.read(t, "a/new.txt"); got != "x1\n<absent><absent>" {
		t.Fatalf("tree %q", got)
	}
	if got := accepted(t, h.k); !slices.Equal(got, []string{"A"}) {
		t.Fatalf("accepted %v", got)
	}
	// A worker for an accepted assignment is refused at spawn.
	errs := h.traced("tool_error")
	if len(errs) != 1 || !strings.Contains(errs[0].Detail, agentflow.ErrAlreadyAccepted.Error()) {
		t.Fatalf("tool errors %+v", errs)
	}
	if n := len(h.children(t, summary.EntryPID)); n != 3 {
		t.Fatalf("%d workers", n)
	}
}

// A spawn may not grant what its spawner may not, nor what a live worker
// holds; a worker cancelled with its spawner leaves no patch.
func TestWorkerSpawnRefusalsAndNoPatchWhenKilled(t *testing.T) {
	var h *workerHarness
	h = newWorkerHarness(t, scriptFactory{
		"supervisor": func(_ context.Context, _ kernel.Process, step int) (runtime.GenerateAction, error) {
			switch step {
			case 0:
				return spawnWorker("shared", "", true), nil // not the supervisor's to grant
			case 1:
				return spawnWorker("a", "hold", true), nil // holds a/ until cancelled
			case 2:
				return spawnWorker("a/sub", "", true), nil // inside a/, held
			case 3:
				return spawnWorker("../etc", "", true), nil
			case 4:
				return spawnWorker("", "", true), nil
			}
			return asyncExit(0, "left"), nil
		},
		"worker": func(ctx context.Context, p kernel.Process, step int) (runtime.GenerateAction, error) {
			if step == 0 {
				return asyncTool("write_file", map[string]string{"path": filepath.Join(p.Metadata[agentflow.WorkspaceMetadata], "a", "x.txt"), "content": "half\n"}), nil
			}
			<-ctx.Done()
			return runtime.GenerateAction{}, ctx.Err()
		},
	})
	summary := h.run(t, h.spec(3))
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	errs := h.traced("tool_error")
	wants := []string{"may not grant write access to shared", "is held by live worker", "not a directory inside the tree", "names write_paths"}
	if len(errs) != len(wants) {
		t.Fatalf("tool errors %+v", errs)
	}
	for i, want := range wants {
		if !strings.Contains(errs[i].Detail, want) {
			t.Errorf("error %d: %q lacks %q", i, errs[i].Detail, want)
		}
	}
	if ps := h.patches(t); len(ps) != 0 {
		t.Fatalf("a killed worker left patches %v", ps)
	}
	if got := h.read(t, "a/x.txt"); got != "x0\n" {
		t.Fatalf("tree %q", got)
	}
}

func TestWorkersContract(t *testing.T) {
	h := newWorkerHarness(t, scriptFactory{})
	if err := h.spec(2).Validate(); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*agentflow.WorkflowSpec){
		"no integration":    func(s *agentflow.WorkflowSpec) { s.Integration = nil },
		"copy_from differs": func(s *agentflow.WorkflowSpec) { s.Workers.CopyFrom = h.root },
		"root inside tree":  func(s *agentflow.WorkflowSpec) { s.Workers.Root = filepath.Join(h.tree, "w") },
		"unknown agent":     func(s *agentflow.WorkflowSpec) { s.Workers.Agent = "nobody" },
		"run not granted":   func(s *agentflow.WorkflowSpec) { s.Integration.Capabilities.Tools = nil },
	} {
		spec := h.spec(2)
		change(&spec)
		if err := spec.Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	spec := h.spec(2)
	spec.Workers, spec.Integration = nil, nil
	if err := spec.Validate(); err == nil || !strings.Contains(err.Error(), "has no integration") {
		t.Fatalf("integrate without integration: %v", err)
	}
}
