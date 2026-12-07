package agentflow_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
)

const loopGuardReason = "repeated unsuccessful tool call suppressed after prior loop warning; agent did not adjust"

// readAction reads path, as an agent caught in a loop does.
func readAction(path string) map[string]any {
	return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "read_file", "args": map[string]any{"path": path}}}
}

// loopGuarded is five identical reads: three succeed, the fourth is
// suppressed with a warning, and the fifth ends the agent (the loop guard).
func loopGuarded(path string) []map[string]any {
	return []map[string]any{readAction(path), readAction(path), readAction(path), readAction(path), readAction(path)}
}

// readerSpec has a coordinator that may delegate to a reader, by a delegate
// action or by spawn_agent, and a verifier, under policy.
func readerSpec(policy string) agentflow.WorkflowSpec {
	spec := agentflow.WorkflowSpec{
		Name:       "reader",
		EntryAgent: "coordinator",
		Agents: []agentflow.AgentSpec{
			{ID: "coordinator", SystemPrompt: "Coordinate.", AllowedAgents: []string{"reader", "verifier"},
				Capabilities: capability.Set{Tools: []string{"spawn_agent"}},
				Delegable:    capability.Set{Tools: []string{"read_file"}}},
			{ID: "reader", SystemPrompt: "Read.", Capabilities: capability.Set{Tools: []string{"read_file"}}},
			{ID: "verifier", SystemPrompt: "Verify.", Capabilities: capability.Set{Tools: []string{"read_file"}}},
		},
	}
	if policy != "" {
		spec.Verification = &agentflow.VerificationSpec{Policy: policy, Verifier: "verifier"}
	}
	return spec
}

type failedRun struct {
	f       exitFixture
	summary agentflow.RunSummary
	err     error
}

func runReader(t *testing.T, spec agentflow.WorkflowSpec, legacy bool, script func(input string) []map[string]any) failedRun {
	t.Helper()
	input := filepath.Join(t.TempDir(), "input.txt")
	if err := os.WriteFile(input, []byte("data"), 0o644); err != nil {
		t.Fatal(err)
	}
	f := newExitFixture(t, &sequenceCompleter{actions: script(input)})
	f.engine.NoFailedDelegation = legacy
	summary, err := f.engine.Run(context.Background(), spec, agentflow.RunRequest{Goal: "go", InputPaths: []string{input}})
	return failedRun{f: f, summary: summary, err: err}
}

// childExit is the kernel's record of the one process agentID ran as.
func (r failedRun) childExit(t *testing.T, agentID string) kernel.ExitStatus {
	t.Helper()
	processes, err := r.f.kernel.Processes()
	if err != nil {
		t.Fatal(err)
	}
	for _, process := range processes {
		if process.Metadata["agent_id"] == agentID && process.ExitStatus != nil {
			return *process.ExitStatus
		}
	}
	t.Fatalf("no exited %s", agentID)
	return kernel.ExitStatus{}
}

// recordsOf lists the artifacts of type kind whose metadata key is value.
func (r failedRun) recordsOf(t *testing.T, kind, key, value string) int {
	t.Helper()
	records, err := r.f.store.List()
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, record := range records {
		if record.Type == kind && record.Metadata[key] == value {
			n++
		}
	}
	return n
}

func (r failedRun) events(t *testing.T, kind string) int {
	t.Helper()
	events, err := r.f.kernel.Events()
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, event := range events {
		if event.Type == kind {
			n++
		}
	}
	return n
}

func (r failedRun) hasSummary(t *testing.T) bool {
	t.Helper()
	if r.summary.ResultID == "" {
		return false
	}
	record, err := r.f.store.Metadata(r.summary.ResultID)
	return err == nil && record.Type == "workflow_summary"
}

// A delegated agent the loop guard ends is a failed delegation: its
// delegator reads why in a delegate_result and goes on, the run ends with a
// workflow_summary, and a root exit 0 says nothing of the child. Before
// failed delegations, the same failure ended the whole run with no summary.
func TestALoopGuardedChildIsAFailedDelegation(t *testing.T) {
	script := func(input string) []map[string]any {
		actions := []map[string]any{delegateAction("reader")}
		actions = append(actions, loopGuarded(input)...)
		return append(actions, exitWith(0, "went on without the reader", false))
	}
	run := runReader(t, readerSpec(""), false, script)
	if run.err != nil {
		t.Fatalf("the run should go on past a failed delegation: %v", run.err)
	}
	if child := run.childExit(t, "reader"); child.Code != 1 || child.Reason != loopGuardReason || child.Origin != kernel.ExitOriginRuntime || child.Checkpoint == "" {
		t.Fatalf("reader exit = %+v", child)
	}
	if run.events(t, agentflow.DelegationFailedEvent) != 1 {
		t.Fatal("the failed delegation should be marked in the kernel log")
	}
	if status := run.f.rootStatus(t, run.summary); status.Code != 0 {
		t.Fatalf("root exit = %+v", status)
	}
	if !run.hasSummary(t) || run.recordsOf(t, "agent_run", "agent_id", "reader") != 1 {
		t.Fatalf("want a workflow_summary and the reader's agent_run: summary %q", run.summary.ResultID)
	}

	legacy := runReader(t, readerSpec(""), true, script)
	if legacy.err == nil || legacy.err.Error() != loopGuardReason || !errors.Is(legacy.err, runtime.ErrAgentFailed) {
		t.Fatalf("before failed delegations the loop guard ended the run: %v", legacy.err)
	}
	if legacy.hasSummary(t) {
		t.Fatal("before failed delegations such a run had no workflow_summary")
	}
}

// spawn_agent comes back the same way: a tool result with the child's exit,
// where before it was a tool_error.
func TestALoopGuardedSpawnIsAFailedDelegation(t *testing.T) {
	spawn := map[string]any{"type": "tool", "tool_call": map[string]any{"name": "spawn_agent", "args": map[string]any{"agent_id": "reader", "goal": "read it"}}}
	script := func(input string) []map[string]any {
		actions := []map[string]any{spawn}
		actions = append(actions, loopGuarded(input)...)
		return append(actions, exitWith(0, "done", false))
	}
	run := runReader(t, readerSpec(""), false, script)
	if run.err != nil || !run.hasSummary(t) {
		t.Fatalf("run = %v, summary %q", run.err, run.summary.ResultID)
	}
	if results, errs := run.recordsOf(t, "tool_result", "tool", "spawn_agent"), run.recordsOf(t, "tool_error", "tool", "spawn_agent"); results != 1 || errs != 0 {
		t.Fatalf("spawn_agent results %d, errors %d; want the failed child as a result", results, errs)
	}
	legacy := runReader(t, readerSpec(""), true, script)
	if legacy.err != nil || legacy.recordsOf(t, "tool_error", "tool", "spawn_agent") != 1 {
		t.Fatalf("before, spawn_agent reported the failure as a tool_error: %v", legacy.err)
	}
}

// A verifier the loop guard ends judged nothing: the work is unverified,
// the gate refuses a required policy (retryable: verifying again is the
// remedy), and the run still ends with a workflow_summary.
func TestAVerifierThatDiesLeavesTheWorkUnverified(t *testing.T) {
	script := func(input string) []map[string]any {
		actions := []map[string]any{delegateAction("verifier")}
		actions = append(actions, loopGuarded(input)...)
		return append(actions, exitWith(0, "done", false))
	}
	run := runReader(t, readerSpec("required"), false, script)
	if run.err != nil || !run.hasSummary(t) {
		t.Fatalf("run = %v, summary %q", run.err, run.summary.ResultID)
	}
	verdict := run.summary.Verification
	if verdict == nil || verdict.Status != agentflow.VerdictUnverified || !strings.Contains(verdict.Reason, "ended without a judgement ("+loopGuardReason+")") {
		t.Fatalf("verdict = %+v", verdict)
	}
	status := run.f.rootStatus(t, run.summary)
	if status.Code != 1 || !status.Retryable || !strings.HasPrefix(status.Reason, "verification required: verifier "+verdict.VerifierPID+" ended without a judgement") {
		t.Fatalf("root exit = %+v", status)
	}
	legacy := runReader(t, readerSpec("required"), true, script)
	if legacy.err == nil || legacy.hasSummary(t) {
		t.Fatalf("before, a verifier the loop guard ended ended the run: %v", legacy.err)
	}
}

// A verifier at its step limit is not a failed delegation's verifier: where
// no evidence is declared its exit still fails the work, as before.
func TestAVerifierAtItsStepLimitStillFailsTheWork(t *testing.T) {
	spec := readerSpec("required")
	spec.Agents[2].MaxSteps = 2
	script := func(input string) []map[string]any {
		return []map[string]any{delegateAction("verifier"), readAction(input), readAction(input), exitWith(0, "done", false)}
	}
	for _, legacy := range []bool{false, true} {
		run := runReader(t, spec, legacy, script)
		if run.err != nil {
			t.Fatal(run.err)
		}
		if child := run.childExit(t, "verifier"); child.Reason != "step limit exceeded" || child.Origin != kernel.ExitOriginRuntime {
			t.Fatalf("verifier exit = %+v", child)
		}
		if verdict := run.summary.Verification; verdict.Status != agentflow.VerdictFail {
			t.Fatalf("legacy %t: verdict = %+v", legacy, verdict)
		}
	}
}

// A verifier's own failing exit is still a judgement: the work fails.
func TestAVerifiersOwnFailureStillFailsTheWork(t *testing.T) {
	run := runReader(t, readerSpec("required"), false, func(string) []map[string]any {
		return []map[string]any{delegateAction("verifier"), exitWith(1, "FAIL: wrong", false), exitWith(0, "done", false)}
	})
	if run.err != nil || run.summary.Verification.Status != agentflow.VerdictFail {
		t.Fatalf("run = %v, verdict %+v", run.err, run.summary.Verification)
	}
}

// cancellingCompleter cancels the run at its nth call: a failure of what
// the agent runs on, not of the agent.
type cancellingCompleter struct {
	sequenceCompleter
	at     int
	cancel context.CancelFunc
}

func (c *cancellingCompleter) CompleteJSON(ctx context.Context, system, user string, target any) error {
	if c.calls == c.at {
		c.cancel()
	}
	return c.sequenceCompleter.CompleteJSON(ctx, system, user, target)
}

// Infrastructure failures stay fatal: a run cancelled while a delegated
// agent works ends, and its delegator gets no delegate_result.
func TestACancelledChildStillEndsTheRun(t *testing.T) {
	input := filepath.Join(t.TempDir(), "input.txt")
	if err := os.WriteFile(input, []byte("data"), 0o644); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	completer := &cancellingCompleter{sequenceCompleter: sequenceCompleter{actions: []map[string]any{
		delegateAction("reader"), readAction(input), readAction(input), exitWith(0, "done", false),
	}}, at: 2, cancel: cancel}
	f := newExitFixture(t, completer)
	_, err := f.engine.Run(ctx, readerSpec(""), agentflow.RunRequest{Goal: "go", InputPaths: []string{input}})
	if err == nil {
		t.Fatal("a cancelled run should end with an error")
	}
	if completer.calls != 3 {
		t.Fatalf("the coordinator went on after the cancel: %d calls", completer.calls)
	}
}
