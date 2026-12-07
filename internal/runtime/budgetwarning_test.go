package runtime_test

import (
	"context"
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
	"aos/internal/runtime"
)

// warningsOf runs an agent that only talks until set's budgets warn it, with pending as its
// VerifierPending, and returns every budget warning its last request held.
func warningsOf(t *testing.T, set capability.Set, maxSteps int, nap time.Duration, configure func(*runtime.AgentRuntime)) []string {
	t.Helper()
	k, store, process, _ := budgetFixture(t, set)
	var last []runtime.Message
	backend := &funcBackend{fn: func(call int, _ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
		last = request.History
		if call == 1 {
			time.Sleep(nap)
		}
		if call >= maxSteps {
			return exitResult("done"), nil
		}
		return messageAction("working"), nil
	}}
	agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Backend: backend, MaxSteps: maxSteps}
	configure(agent)
	if _, err := agent.Run(context.Background(), process.PID, nil); err != nil {
		t.Fatal(err)
	}
	var warnings []string
	for _, message := range last {
		if strings.HasPrefix(message.Content, "budget warning:") {
			warnings = append(warnings, message.Content)
		}
	}
	return warnings
}

// While the work lacks a fresh passing verdict under a required gate, a budget warning, of steps or of
// time, says to delegate to the verifier, not to exit; with the verdict, or for a frozen arm, it is as it was.
func TestABudgetWarningPointsAtAVerifierStillOwed(t *testing.T) {
	const old = "Commit your best answer now: write or submit what you have, then exit."
	const owed = "Delegate to evaluator now: the work has no fresh passing verdict from evaluator, and a run that ends without one is refused."
	advisory := capability.Set{Budget: capability.Budget{Seconds: 1}}
	for _, test := range []struct {
		name      string
		configure func(*runtime.AgentRuntime)
		then      string
	}{
		{"no verdict", func(r *runtime.AgentRuntime) { r.VerifierPending = func() string { return "evaluator" } }, owed},
		{"a fresh pass", func(r *runtime.AgentRuntime) { r.VerifierPending = func() string { return "" } }, old},
		{"not the entry agent, or no required gate", func(*runtime.AgentRuntime) {}, old},
		{"a frozen arm", func(r *runtime.AgentRuntime) {
			r.VerifierPending = func() string { return "evaluator" }
			r.Recall = runtime.RecallOff()
		}, old},
	} {
		t.Run(test.name, func(t *testing.T) {
			steps := warningsOf(t, capability.Set{}, 5, 0, test.configure)
			if len(steps) != 1 || steps[0] != "budget warning: 1 of 5 steps are left, this one included. "+test.then {
				t.Fatalf("steps: %q", steps)
			}
			// The time warning, and the steps warning at the last of 4 steps beside it.
			clock := warningsOf(t, advisory, 4, 1100*time.Millisecond, test.configure)
			if len(clock) != 2 || clock[0] != "budget warning: less than 10% of the time is left. "+test.then ||
				clock[1] != "budget warning: 1 of 4 steps are left, this one included. "+test.then {
				t.Fatalf("time: %q", clock)
			}
		})
	}
}
