package agentflow

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
	"aos/internal/tree"
)

// Workers, patches and integration (spec workers and integration, Ch 16
// G3-G7).
//
// A spawn of the workers' agent names write_paths, directories of the
// integrated tree, and an assignment. The engine checks the assignment was
// not accepted already, that the spawner may grant those directories, and
// that no live worker holds any of them; copies the integrated tree into a
// new directory; spawns the worker with that copy as its workspace and
// write access to those directories of it only; and leases each directory
// (by its path in the integrated tree) to the worker for its life. When the
// worker exits on its own, the engine compares its copy with the copy's
// base and records a patch artifact. integrate applies patches to the
// integrated tree file by file, only where each file is still what the
// patch's base had, builds after each, and backs a patch out if the build
// fails; an accepted patch is recorded once per assignment. verify runs the
// check command on the integrated tree. Neither takes a model step.

const (
	// Artifact types.
	AssignmentArtifact   = "assignment"
	TreeSnapshotArtifact = "tree_snapshot"
	PatchArtifact        = "patch"
	MergeReportArtifact  = "merge_report"
	VerifyReportArtifact = "verify_report"
	// PatchAcceptedEvent records an accepted patch, once per assignment.
	PatchAcceptedEvent = "patch.accepted"
	// Worker metadata.
	AssignmentMetadata = "assignment"
	AttemptMetadata    = "attempt"
	WorkspaceMetadata  = "workspace"
	// IntegrateTool and VerifyTool are the engine's integration tools.
	IntegrateTool = "integrate"
	VerifyTool    = "verify"

	workerLeaseTTL       = 24 * time.Hour
	defaultIntegrationTO = 600
)

// ErrWorkerSpawn is a worker spawn the engine refused; ErrAlreadyAccepted
// one whose assignment has an accepted patch.
var (
	ErrWorkerSpawn     = errors.New("worker spawn refused")
	ErrAlreadyAccepted = errors.New("assignment already accepted")
)

// workerGrant is what a worker spawn was given.
type workerGrant struct {
	assignment   string
	attempt      int
	paths        []string // directories of the tree, slash-relative
	copy         string
	base         tree.Snapshot
	assignmentID string
	baseID       string
}

// Patch is a patch artifact's payload. A file's content is the worker's
// copy's file at that path, whose sha256 must still be New when it is read.
type Patch struct {
	Assignment string        `json:"assignment"`
	Attempt    int           `json:"attempt"`
	BaseTree   string        `json:"base_tree"`
	WorkerPID  string        `json:"worker_pid"`
	WorkerExit int           `json:"worker_exit_code"`
	Workspace  string        `json:"workspace"`
	WritePaths []string      `json:"write_paths"`
	Files      []tree.Change `json:"files"`
	// Violations are changed paths outside the grant, which the sandbox
	// should make impossible; a patch with any is never applied.
	Violations []string `json:"violations,omitempty"`
}

// workerState is the run's integration state.
type workerState struct {
	mu       sync.Mutex
	attempts map[string]int
}

var assignmentName = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// isWorker reports whether a spawn of agentID gets a worker's copy.
func isWorker(spec WorkflowSpec, agentID string) bool {
	return spec.Workers != nil && spec.Workers.Agent == agentID
}

// prepareWorker checks a worker spawn and makes its copy.
func (e *Engine) prepareWorker(spec WorkflowSpec, grantor kernel.Process, call runtime.DelegateCall) (*workerGrant, error) {
	w := spec.Workers
	if e.Leases == nil {
		return nil, fmt.Errorf("%w: workers need the lease manager", ErrWorkerSpawn)
	}
	var paths []string
	for _, p := range strings.Split(call.WritePaths, ",") {
		if strings.TrimSpace(p) == "" {
			continue
		}
		clean, err := tree.CleanRel(p)
		if err != nil {
			return nil, fmt.Errorf("%w: write_paths: %v", ErrWorkerSpawn, err)
		}
		paths = append(paths, clean)
	}
	if len(paths) == 0 {
		return nil, fmt.Errorf("%w: a spawn of %s names write_paths, the tree's directories it may change (comma-separated)", ErrWorkerSpawn, w.Agent)
	}
	sort.Strings(paths)
	for i := 1; i < len(paths); i++ {
		if tree.Under(paths[i], paths[i-1]) {
			return nil, fmt.Errorf("%w: write_paths %s and %s overlap", ErrWorkerSpawn, paths[i-1], paths[i])
		}
	}
	assignment := call.Assignment
	if assignment == "" {
		assignment = strings.Join(paths, "+")
	}
	accepted, err := e.acceptedAssignments()
	if err != nil {
		return nil, err
	}
	if _, ok := accepted[assignment]; ok {
		return nil, fmt.Errorf("%w: %s has an accepted patch (%s); a worker for it would only redo it", ErrAlreadyAccepted, assignment, accepted[assignment])
	}
	// The spawner grants what it may grant in the integrated tree.
	grantable := capability.Union(grantor.CapabilitySet, grantor.Delegable)
	for _, p := range paths {
		target := filepath.Join(spec.Integration.Tree, filepath.FromSlash(p))
		if !(capability.Evaluator{}).CanWrite(target, grantor.Mounts, grantable) {
			return nil, fmt.Errorf("%w: %s may not grant write access to %s of the tree", ErrWorkerSpawn, grantor.PID, p)
		}
	}
	// No live worker may hold any of them, or anything inside or around them.
	leases, err := e.Leases.List()
	if err != nil {
		return nil, err
	}
	for _, held := range leases {
		rel, err := filepath.Rel(spec.Integration.Tree, held.Resource)
		if err != nil || rel == ".." || strings.HasPrefix(rel, "../") || !filepath.IsAbs(held.Resource) {
			continue
		}
		rel = filepath.ToSlash(rel)
		for _, p := range paths {
			if tree.Under(p, rel) || tree.Under(rel, p) {
				return nil, fmt.Errorf("%w: %s is held by live worker %s (%s); wait for it, or assign other directories", ErrWorkerSpawn, rel, held.OwnerPID, p)
			}
		}
	}
	// The copy is taken under the integration lock, so it is never of a
	// half-applied tree.
	state := e.workerState()
	state.mu.Lock()
	defer state.mu.Unlock()
	state.attempts[assignment]++
	attempt := state.attempts[assignment]
	name := assignmentName.ReplaceAllString(assignment, "_")
	copyDir := filepath.Join(w.Root, fmt.Sprintf("%s-%d", name, attempt))
	for n := 2; ; n++ {
		if _, err := os.Lstat(copyDir); os.IsNotExist(err) {
			break
		}
		copyDir = filepath.Join(w.Root, fmt.Sprintf("%s-%d-%d", name, attempt, n))
	}
	if err := os.MkdirAll(w.Root, 0o755); err != nil {
		return nil, err
	}
	if err := tree.Copy(w.CopyFrom, copyDir); err != nil {
		return nil, err
	}
	base, err := tree.Take(copyDir)
	if err != nil {
		return nil, err
	}
	snapshot, err := e.Artifacts.CreateJSON(TreeSnapshotArtifact, grantor.PID, base, nil, map[string]string{"tree": base.Hash})
	if err != nil {
		return nil, err
	}
	record, err := e.Artifacts.CreateJSON(AssignmentArtifact, grantor.PID, map[string]any{
		"assignment": assignment, "attempt": attempt, "write_paths": paths, "base_tree": base.Hash, "workspace": copyDir,
	}, []string{snapshot.ID}, map[string]string{"assignment": assignment, "attempt": strconv.Itoa(attempt)})
	if err != nil {
		return nil, err
	}
	return &workerGrant{assignment: assignment, attempt: attempt, paths: paths, copy: copyDir, base: base, assignmentID: record.ID, baseID: snapshot.ID}, nil
}

// workerState is the run's; Run makes it when the workflow has workers or
// an integration.
func (e *Engine) workerState() *workerState {
	return e.workers
}

// grantWorker gives a worker's spawn its copy: the workspace mount, read
// access to the copy and write access to its directories only.
func (g *workerGrant) apply(mounts []capability.Mount, set capability.Set, metadata map[string]string) ([]capability.Mount, capability.Set) {
	mounts = append(slices.Clone(mounts), capability.Mount{Name: tools.WorkspaceMount, HostPath: g.copy})
	set.ReadPaths = append(slices.Clone(set.ReadPaths), g.copy)
	set.WritePaths = nil
	for _, p := range g.paths {
		set.WritePaths = append(set.WritePaths, filepath.Join(g.copy, filepath.FromSlash(p)))
	}
	metadata[AssignmentMetadata] = g.assignment
	metadata[AttemptMetadata] = strconv.Itoa(g.attempt)
	metadata[WorkspaceMetadata] = g.copy
	return mounts, set
}

// note is what the worker is told of its grant, after its goal.
func (g *workerGrant) note() string {
	var dirs []string
	for _, p := range g.paths {
		dirs = append(dirs, filepath.Join(g.copy, filepath.FromSlash(p)))
	}
	return fmt.Sprintf("\n\nYour workspace is a private copy of the tree at %s (assignment %s, attempt %d). You may write only in: %s. When you exit, the engine collects what you changed there as a patch.", g.copy, g.assignment, g.attempt, strings.Join(dirs, ", "))
}

// leaseWorker leases each of a worker's directories, by its path in the
// integrated tree, to the worker; the lease ends when it exits.
func (e *Engine) leaseWorker(spec WorkflowSpec, g *workerGrant, pid string) error {
	for _, p := range g.paths {
		if _, err := e.Leases.Acquire(filepath.Join(spec.Integration.Tree, filepath.FromSlash(p)), pid, workerLeaseTTL); err != nil {
			return fmt.Errorf("%w: lease on %s: %v", ErrWorkerSpawn, p, err)
		}
	}
	return nil
}

// finishWorker records a worker's patch once it has exited on its own. A
// worker that was killed, cancelled or failed by the engine has none, so
// nothing of its copy can reach the tree.
func (e *Engine) finishWorker(g *workerGrant, run *AgentRun, err error) error {
	if err != nil || run.Status == runtime.DelegateWaiting || run.PID == "" || killed(run.ExitStatus) {
		return nil
	}
	now, takeErr := tree.Take(g.copy)
	if takeErr != nil {
		return takeErr
	}
	patch := Patch{Assignment: g.assignment, Attempt: g.attempt, BaseTree: g.base.Hash, WorkerPID: run.PID,
		WorkerExit: run.ExitStatus.Code, Workspace: g.copy, WritePaths: g.paths, Files: tree.Diff(g.base, now)}
	for _, change := range patch.Files {
		inside := false
		for _, p := range g.paths {
			if tree.Under(change.Path, p) {
				inside = true
				break
			}
		}
		switch {
		case !inside:
			patch.Violations = append(patch.Violations, change.Path)
		case change.New != "" && !tree.Regular(change.New):
			// A symlink would make the engine read for the worker whatever
			// it points at; only regular files are ever applied.
			patch.Violations = append(patch.Violations, change.Path+" ("+strings.SplitN(change.New, ":", 2)[0]+", not a regular file)")
		}
	}
	record, createErr := e.Artifacts.CreateJSON(PatchArtifact, run.PID, patch, []string{g.assignmentID, g.baseID}, map[string]string{
		"assignment": g.assignment, "attempt": strconv.Itoa(g.attempt), "base_tree": g.base.Hash, "worker_pid": run.PID,
		"files": strconv.Itoa(len(patch.Files)),
	})
	if createErr != nil {
		return createErr
	}
	run.PatchID = record.ID
	return nil
}

// killed reports an exit by a kill (runtime.ErrKilled): what its copy
// holds is whatever the kill interrupted, never a patch.
func killed(status kernel.ExitStatus) bool {
	return status.Code == 137 && strings.HasPrefix(status.Reason, runtime.ErrKilled.Error()+":")
}

// acceptedAssignments are the assignments with an accepted patch, from the
// kernel's durable record, each with its patch.
func (e *Engine) acceptedAssignments() (map[string]string, error) {
	events, err := e.Kernel.Events()
	if err != nil {
		return nil, err
	}
	accepted := map[string]string{}
	for _, event := range events {
		if event.Type == PatchAcceptedEvent {
			accepted[event.Data["assignment"]] = event.Data["patch"]
		}
	}
	return accepted, nil
}

// MergeEntry is one patch's outcome in a merge report.
type MergeEntry struct {
	Patch      string   `json:"patch"`
	Assignment string   `json:"assignment,omitempty"`
	Outcome    string   `json:"outcome"` // applied, conflict, semantic_conflict, refused
	Files      []string `json:"files,omitempty"`
	Conflicts  []string `json:"conflicts,omitempty"`
	Reason     string   `json:"reason,omitempty"`
	Output     string   `json:"output,omitempty"`
}

// MergeReport is the integrate tool's record.
type MergeReport struct {
	Before  string       `json:"tree_before"`
	After   string       `json:"tree_after"`
	Entries []MergeEntry `json:"entries"`
}

// Merge outcomes.
const (
	MergeApplied  = "applied"
	MergeConflict = "conflict"
	MergeSemantic = "semantic_conflict"
	MergeRefused  = "refused"
)

// engineTools are the integration tools, when the workflow has one.
func (e *Engine) engineTools(spec WorkflowSpec) map[string]runtime.EngineTool {
	if spec.Integration == nil {
		return nil
	}
	return map[string]runtime.EngineTool{
		IntegrateTool: func(ctx context.Context, process kernel.Process, call runtime.ToolCall) (tools.Result, error) {
			return e.integrate(ctx, spec, process, call.Args["patches"])
		},
		VerifyTool: func(ctx context.Context, process kernel.Process, _ runtime.ToolCall) (tools.Result, error) {
			return e.verify(ctx, spec, process)
		},
	}
}

// integrate applies patches, in the order named, to the integrated tree.
func (e *Engine) integrate(ctx context.Context, spec WorkflowSpec, caller kernel.Process, patches string) (tools.Result, error) {
	var ids []string
	for _, id := range strings.Split(patches, ",") {
		if id = strings.TrimSpace(id); id != "" {
			ids = append(ids, id)
		}
	}
	if len(ids) == 0 {
		return tools.Result{}, errors.New("integrate needs patches: comma-separated patch artifact ids, applied in that order")
	}
	state := e.workerState()
	state.mu.Lock()
	defer state.mu.Unlock()
	treeDir := spec.Integration.Tree
	before, err := tree.Take(treeDir)
	if err != nil {
		return tools.Result{}, err
	}
	report := MergeReport{Before: before.Hash}
	for _, id := range ids {
		entry, err := e.applyPatch(ctx, spec, caller, id)
		if err != nil {
			return tools.Result{}, err
		}
		report.Entries = append(report.Entries, entry)
	}
	after, err := tree.Take(treeDir)
	if err != nil {
		return tools.Result{}, err
	}
	report.After = after.Hash
	record, err := e.Artifacts.CreateJSON(MergeReportArtifact, caller.PID, report, ids, map[string]string{"tree_before": before.Hash, "tree_after": after.Hash})
	if err != nil {
		return tools.Result{}, err
	}
	byOutcome := map[string][]string{}
	for _, entry := range report.Entries {
		byOutcome[entry.Outcome] = append(byOutcome[entry.Outcome], entry.Patch)
	}
	output := map[string]string{"report_id": record.ID, "tree": after.Hash}
	var lines []string
	for _, entry := range report.Entries {
		line := entry.Patch + ": " + entry.Outcome
		if len(entry.Conflicts) > 0 {
			line += " (files changed since the patch's base: " + strings.Join(entry.Conflicts, ", ") + ")"
		}
		if entry.Reason != "" {
			line += " (" + entry.Reason + ")"
		}
		if entry.Output != "" {
			line += "\n" + entry.Output
		}
		lines = append(lines, line)
	}
	output["entries"] = strings.Join(lines, "\n")
	for _, outcome := range []string{MergeApplied, MergeConflict, MergeSemantic, MergeRefused} {
		if len(byOutcome[outcome]) > 0 {
			output[outcome] = strings.Join(byOutcome[outcome], ",")
		}
	}
	return tools.Result{Tool: IntegrateTool, Summary: fmt.Sprintf("integrated %d of %d patches", len(byOutcome[MergeApplied]), len(ids)), Output: output}, nil
}

// applyPatch applies one patch, or records why not. Only an engine failure
// (the stores, the file system) is an error.
func (e *Engine) applyPatch(ctx context.Context, spec WorkflowSpec, caller kernel.Process, id string) (MergeEntry, error) {
	entry := MergeEntry{Patch: id}
	meta, err := e.Artifacts.Metadata(id)
	if err != nil || meta.Type != PatchArtifact {
		entry.Outcome, entry.Reason = MergeRefused, "not a patch artifact"
		return entry, nil
	}
	var patch Patch
	if err := e.Artifacts.ReadJSON(id, &patch); err != nil {
		return entry, err
	}
	entry.Assignment = patch.Assignment
	accepted, err := e.acceptedAssignments()
	if err != nil {
		return entry, err
	}
	switch {
	case accepted[patch.Assignment] != "":
		entry.Outcome, entry.Reason = MergeRefused, fmt.Sprintf("already accepted: assignment %s has patch %s", patch.Assignment, accepted[patch.Assignment])
		return entry, nil
	case len(patch.Violations) > 0:
		entry.Outcome, entry.Reason = MergeRefused, "changes outside the worker's grant: "+strings.Join(patch.Violations, ", ")
		return entry, nil
	case len(patch.Files) == 0:
		entry.Outcome, entry.Reason = MergeRefused, "the patch changes nothing"
		return entry, nil
	}
	for _, change := range patch.Files {
		if change.New != "" && !tree.Regular(change.New) {
			entry.Outcome, entry.Reason = MergeRefused, change.Path+" is not a regular file in the patch"
			return entry, nil
		}
	}
	treeDir := spec.Integration.Tree
	// Compare and swap, file by file: every file must still be what the
	// patch's base had, or nothing of the patch is written.
	for _, change := range patch.Files {
		entry.Files = append(entry.Files, change.Path)
		current, err := tree.FileSHA(filepath.Join(treeDir, filepath.FromSlash(change.Path)))
		if err != nil {
			return entry, err
		}
		if current != change.Base {
			entry.Conflicts = append(entry.Conflicts, change.Path)
		}
	}
	if len(entry.Conflicts) > 0 {
		entry.Outcome = MergeConflict
		return entry, nil
	}
	for _, change := range patch.Files {
		if change.New == "" {
			continue
		}
		sum, err := tree.FileSHA(filepath.Join(patch.Workspace, filepath.FromSlash(change.Path)))
		if err != nil {
			return entry, err
		}
		if sum != change.New {
			entry.Outcome, entry.Reason = MergeRefused, fmt.Sprintf("the worker's copy of %s changed after its patch was made", change.Path)
			return entry, nil
		}
	}
	// Keep what is there, to back the patch out if the build fails: each
	// file's bytes, and the directories the patch will create.
	type saved struct {
		data []byte
		mode os.FileMode
		ok   bool
	}
	backup := map[string]saved{}
	var created []string
	for _, change := range patch.Files {
		path := filepath.Join(treeDir, filepath.FromSlash(change.Path))
		if f, info, err := tree.OpenRegular(path); err == nil {
			data, err := io.ReadAll(f)
			f.Close()
			if err != nil {
				return entry, err
			}
			backup[change.Path] = saved{data, info.Mode().Perm(), true}
		} else if !os.IsNotExist(err) && !errors.Is(err, syscall.ENOTDIR) {
			return entry, err
		}
		if change.New == "" {
			continue
		}
		for dir := filepath.Dir(path); dir != treeDir && pathWithin(treeDir, dir); dir = filepath.Dir(dir) {
			if _, err := os.Lstat(dir); os.IsNotExist(err) && !slices.Contains(created, dir) {
				created = append(created, dir)
			}
		}
	}
	restore := func() error {
		for _, change := range patch.Files {
			path := filepath.Join(treeDir, filepath.FromSlash(change.Path))
			if err := os.Remove(path); err != nil && !os.IsNotExist(err) && !errors.Is(err, syscall.ENOTDIR) {
				return err
			}
			if b := backup[change.Path]; b.ok {
				f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, b.mode)
				if err != nil {
					return err
				}
				_, err = f.Write(b.data)
				if err = errors.Join(err, f.Close()); err != nil {
					return err
				}
			}
		}
		// Deepest first; each is empty again once its files are gone.
		sort.Slice(created, func(i, j int) bool { return len(created[i]) > len(created[j]) })
		for _, dir := range created {
			if err := os.Remove(dir); err != nil && !os.IsNotExist(err) {
				return err
			}
		}
		return nil
	}
	// back is what a patch that could not be applied leaves: the tree as it
	// was, and a refusal saying why.
	back := func(reason string) (MergeEntry, error) {
		if err := restore(); err != nil {
			return entry, err
		}
		entry.Outcome, entry.Reason = MergeRefused, reason
		return entry, nil
	}
	for _, change := range patch.Files {
		path := filepath.Join(treeDir, filepath.FromSlash(change.Path))
		if change.New == "" {
			if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
				return back(fmt.Sprintf("could not delete %s: %v", change.Path, err))
			}
			continue
		}
		// Read without following links, hashed as it is copied, and
		// written only if it is still the content the patch names.
		src := filepath.Join(patch.Workspace, filepath.FromSlash(change.Path))
		if _, err := tree.CopyFile(src, path, change.New); err != nil {
			if errors.Is(err, tree.ErrChanged) || errors.Is(err, tree.ErrNotRegular) {
				return back(fmt.Sprintf("the worker's copy of %s changed after its patch was made", change.Path))
			}
			return back(fmt.Sprintf("could not write %s: %v", change.Path, err))
		}
	}
	if spec.Integration.Build != "" {
		code, out, err := e.runIntegration(ctx, spec, caller, spec.Integration.Build)
		if err != nil || code != 0 {
			if restoreErr := restore(); restoreErr != nil {
				return entry, restoreErr
			}
			entry.Outcome, entry.Output = MergeSemantic, out
			if err != nil {
				entry.Reason = err.Error()
			} else {
				entry.Reason = fmt.Sprintf("build exited %d", code)
			}
			return entry, nil
		}
	}
	sha := ""
	if meta, err := e.Artifacts.Metadata(id); err == nil {
		sha = meta.SHA256
	}
	if _, err := e.Kernel.RecordEvent(caller.PID, PatchAcceptedEvent, map[string]string{
		"assignment": patch.Assignment, "patch": id, "patch_sha256": sha, "attempt": strconv.Itoa(patch.Attempt),
	}); err != nil {
		return entry, err
	}
	entry.Outcome = MergeApplied
	return entry, nil
}

// verify runs the check command on the integrated tree.
func (e *Engine) verify(ctx context.Context, spec WorkflowSpec, caller kernel.Process) (tools.Result, error) {
	if spec.Integration.Check == "" {
		return tools.Result{}, errors.New("verify: the workflow's integration has no check command")
	}
	state := e.workerState()
	state.mu.Lock()
	defer state.mu.Unlock()
	snapshot, err := tree.Take(spec.Integration.Tree)
	if err != nil {
		return tools.Result{}, err
	}
	code, out, runErr := e.runIntegration(ctx, spec, caller, spec.Integration.Check)
	report := map[string]any{"tree": snapshot.Hash, "exit_code": code, "output": out}
	if runErr != nil {
		report["error"] = runErr.Error()
		code = -1
	}
	record, err := e.Artifacts.CreateJSON(VerifyReportArtifact, caller.PID, report, nil, map[string]string{"tree": snapshot.Hash, "exit_code": strconv.Itoa(code)})
	if err != nil {
		return tools.Result{}, err
	}
	output := map[string]string{"report_id": record.ID, "tree": snapshot.Hash, "exit_code": strconv.Itoa(code), "output": out}
	if runErr != nil {
		output["error"] = runErr.Error()
	}
	return tools.Result{Tool: VerifyTool, Summary: fmt.Sprintf("verified the integrated tree (exit: %d)", code), Output: output}, nil
}

// integrationOutputLimit keeps the tail of a build's or check's output.
const integrationOutputLimit = 4096

// runIntegration runs command in the integrated tree, confined by the
// integration's own grant.
func (e *Engine) runIntegration(ctx context.Context, spec WorkflowSpec, caller kernel.Process, command string) (int, string, error) {
	integ := spec.Integration
	timeout := integ.TimeoutSeconds
	if timeout <= 0 {
		timeout = defaultIntegrationTO
	}
	set := integ.Capabilities
	if set.MaxRunSeconds < timeout {
		set.MaxRunSeconds = timeout
	}
	result, err := e.Tools.ExecuteContext(ctx, tools.Request{
		Tool:          "run",
		Args:          map[string]string{"command": "cd " + shellQuote(integ.Tree) + " && " + command, "timeout": strconv.Itoa(timeout)},
		CapabilitySet: set,
		Mounts:        integ.Mounts,
		PID:           caller.PID,
	})
	if err != nil {
		return -1, "", err
	}
	code, _ := strconv.Atoi(result.Output["exit_code"])
	out := result.Output["stdout"] + result.Output["stderr"]
	out = strings.ReplaceAll(out, integ.Tree, "<tree>")
	if len(out) > integrationOutputLimit {
		out = out[len(out)-integrationOutputLimit:]
	}
	return code, out, nil
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}
