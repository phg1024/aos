package agentflow_test

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// gatedSpec is an entry agent that writes the work, under policy, with a verifier that reads it.
func (f restartFixture) gatedSpec(policy string) agentflow.WorkflowSpec {
	mounts := []capability.Mount{{Name: tools.WorkspaceMount, HostPath: f.workspace}}
	spec := agentflow.WorkflowSpec{
		Name:       "gated",
		EntryAgent: "coordinator",
		Agents: []agentflow.AgentSpec{
			{ID: "coordinator", SystemPrompt: "Do the work.", AllowedAgents: []string{"verifier"}, MaxSteps: 6, Mounts: mounts,
				Capabilities: capability.Set{Tools: []string{"spawn_agent", "write_file", "read_file"}, ReadPaths: []string{f.workspace}, WritePaths: []string{f.workspace}}},
			{ID: "verifier", SystemPrompt: "Judge.", MaxSteps: 4, Mounts: mounts,
				Capabilities: capability.Set{Tools: []string{"read_file"}, ReadPaths: []string{f.workspace}}},
		},
	}
	if policy != "" {
		spec.Verification = &agentflow.VerificationSpec{Policy: policy, Verifier: "verifier"}
	}
	return spec
}

func talk(runtime.GenerateRequest) runtime.GenerateResult {
	return runtime.GenerateResult{Action: runtime.GenerateAction{Type: "message", Message: "working"}}
}

// The entry agent's step warning, at its sixth and last step, under a required gate: to delegate to the
// verifier while the work has no fresh pass from it, missing or stale, and as it was with a fresh pass,
// with no gate, or before budget_warning.
func TestTheEntryAgentsBudgetWarningUnderARequiredGate(t *testing.T) {
	const owed = "budget warning: 1 of 6 steps are left, this one included. Delegate to verifier now: the work has no fresh passing verdict from verifier, and a run that ends without one is refused."
	const old = "budget warning: 1 of 6 steps are left, this one included. Commit your best answer now: write or submit what you have, then exit."
	type step = func(runtime.GenerateRequest) runtime.GenerateResult
	for _, test := range []struct {
		name     string
		policy   string
		legacy   bool
		steps    func(f restartFixture) []step
		verifier []step
		want     string
	}{
		{"no verdict", "required", false, func(restartFixture) []step { return []step{talk, talk, talk, talk, talk} }, nil, owed},
		{"a fresh pass", "required", false, func(restartFixture) []step { return []step{delegateStep("verifier"), talk, talk, talk, talk} },
			[]step{exitStep(0, false, "PASS")}, old},
		{"a pass gone stale: the work changed after it", "required", false, func(f restartFixture) []step {
			return []step{delegateStep("verifier"), toolStep("write_file", map[string]string{"path": filepath.Join(f.workspace, "work.txt"), "content": "changed"}), talk, talk, talk}
		}, []step{exitStep(0, false, "PASS")}, owed},
		{"a failed verdict", "required", false, func(restartFixture) []step { return []step{delegateStep("verifier"), talk, talk, talk, talk} },
			[]step{exitStep(1, false, "FAIL: wrong")}, owed},
		{"no gate", "", false, func(restartFixture) []step { return []step{talk, talk, talk, talk, talk} }, nil, old},
		{"best effort", "best_effort", false, func(restartFixture) []step { return []step{talk, talk, talk, talk, talk} }, nil, old},
		{"before budget_warning", "required", true, func(restartFixture) []step { return []step{talk, talk, talk, talk, talk} }, nil, old},
	} {
		t.Run(test.name, func(t *testing.T) {
			f := newRestartFixture(t)
			coordinator := &script{replies: append(test.steps(f), exitStep(0, false, "done"))}
			verifier := &script{replies: test.verifier}
			engine := agentflow.Engine{Kernel: f.kernel, Artifacts: f.store, Leases: f.leases, Tools: tools.NewRuntime(),
				Factory: scripts{"coordinator": coordinator, "verifier": verifier}, NoBudgetWarning: test.legacy}
			if _, err := engine.Run(context.Background(), f.gatedSpec(test.policy), agentflow.RunRequest{Goal: "go"}); err != nil {
				t.Fatal(err)
			}
			requests := coordinator.requests()
			if len(requests) != 6 {
				t.Fatalf("%d steps", len(requests))
			}
			var warnings []string
			for _, message := range requests[5].History {
				if strings.HasPrefix(message.Content, "budget warning:") {
					warnings = append(warnings, message.Content)
				}
			}
			if len(warnings) != 1 || warnings[0] != test.want {
				t.Fatalf("warnings %q, want %q", warnings, test.want)
			}
			started := f.events(t, agentflow.RunStartedEvent)
			if want := map[bool]string{false: agentflow.BudgetWarningV1, true: ""}[test.legacy]; len(started) != 1 || started[0].Data[agentflow.BudgetWarningField] != want {
				t.Fatalf("run.started %+v", started)
			}
		})
	}
}
