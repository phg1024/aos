package agentflow_test

import (
	"context"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// runsSpec is a coordinator that delegates to a worker that runs commands.
func (f restartFixture) runsSpec() agentflow.WorkflowSpec {
	worker := capability.Set{Tools: []string{"run"}, ReadPaths: []string{f.workspace}, WritePaths: []string{f.workspace}, UnconfinedRun: true}
	mounts := []capability.Mount{{Name: tools.WorkspaceMount, HostPath: f.workspace}}
	return agentflow.WorkflowSpec{
		Name:       "runs",
		EntryAgent: "coordinator",
		Agents: []agentflow.AgentSpec{
			{ID: "coordinator", SystemPrompt: "Delegate.", AllowedAgents: []string{"worker"}, Mounts: mounts,
				Capabilities: capability.Union(capability.Set{Tools: []string{"spawn_agent"}}, worker)},
			{ID: "worker", SystemPrompt: "Work.", MaxSteps: 8, Capabilities: worker, Mounts: mounts},
		},
	}
}

func runCommand(command string) func(runtime.GenerateRequest) runtime.GenerateResult {
	return toolStep("run", map[string]string{"command": command})
}

// delegateResults is every delegate_result the coordinator was told, in order.
func delegateResults(s *script) []string {
	requests := s.requests()
	var out []string
	for _, message := range requests[len(requests)-1].History {
		if strings.HasPrefix(message.Content, "delegate_result ") {
			out = append(out, message.Content)
		}
	}
	return out
}

// Each delegate_result carries the runtime's record of that delegation's run calls beside the worker's own
// word: how many, and each that ended abnormally with its artifact and event, whatever the worker says.
func TestADelegateResultCarriesTheRuntimesRecordOfItsRuns(t *testing.T) {
	f := newRestartFixture(t)
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), delegateStep("worker"), exitStep(0, false, "done")}}
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		runCommand("exit 9"), runCommand("true"), exitStep(0, false, "status ok, stopped by timeout as planned"),
		runCommand("exit 3"), exitStep(0, false, "all fine"),
	}}
	summary, _ := f.run(t, context.Background(), f.runsSpec(), scripts{"coordinator": coordinator, "worker": worker})
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	told := delegateResults(coordinator)
	if len(told) != 2 {
		t.Fatalf("told %q", told)
	}
	first, second := told[0], told[1]
	for _, want := range []string{
		`exit_reason="status ok, stopped by timeout as planned" exit_retryable=false runs=2 abnormal=1 abnormal_runs=[recorded by the runtime, not the agent's report: art-`,
		`: exit 9 after 0s: "exit 9"] summary= result_artifact=`,
	} {
		if !strings.Contains(first, want) {
			t.Fatalf("the first lacks %q:\n%s", want, first)
		}
	}
	// The second delegation's record has only its own run.
	if !strings.Contains(second, `runs=1 abnormal=1 abnormal_runs=[`) || !strings.Contains(second, `: exit 3 after 0s: "exit 3"]`) || strings.Contains(second, "exit 9") {
		t.Fatalf("the second:\n%s", second)
	}
	// The fact names the outcome artifact and the tool.started event, which the record holds.
	var facts []runtime.RunFacts
	records, err := f.store.List()
	if err != nil {
		t.Fatal(err)
	}
	for _, record := range records {
		if record.Type == "delegate_result" {
			var result runtime.DelegateResult
			if err := f.store.ReadJSON(record.ID, &result); err != nil || result.Runs == nil {
				t.Fatalf("%s: %+v %v", record.ID, result, err)
			}
			facts = append(facts, *result.Runs)
		}
	}
	if len(facts) != 2 {
		t.Fatalf("facts %+v", facts)
	}
	// The store lists in no order: the first delegation's record is the one with two runs.
	if facts[0].Runs != 2 {
		facts[0], facts[1] = facts[1], facts[0]
	}
	fact := facts[0].Abnormal
	if facts[0].Runs != 2 || facts[1].Runs != 1 {
		t.Fatalf("facts %+v", facts)
	}
	if len(fact) != 1 || !strings.Contains(first, fact[0].Artifact+" "+fact[0].Event+" pid=") {
		t.Fatalf("facts %+v, first %s", facts, first)
	}
	events := f.events(t, runtime.ToolStartedEvent)
	found := false
	for _, event := range events {
		found = found || event.ID == fact[0].Event && event.Data["target"] == "exit 9"
	}
	if !found {
		t.Fatalf("no tool.started %s for exit 9", fact[0].Event)
	}
	if started := f.events(t, agentflow.RunStartedEvent); len(started) != 1 || started[0].Data[agentflow.DelegateRunsField] != agentflow.DelegateRunsV1 {
		t.Fatalf("run.started %+v", started)
	}
}

// A run call the runtime suppressed as an unsuccessful repeat never ran, and adds neither to runs= nor to
// abnormal.
func TestASuppressedRepeatIsNotARun(t *testing.T) {
	f := newRestartFixture(t)
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		runCommand("exit 9"), runCommand("exit 9"), exitStep(0, false, "all fine"),
	}}
	summary, _ := f.run(t, context.Background(), f.runsSpec(), scripts{"coordinator": coordinator, "worker": worker})
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	suppressed := 0
	records, err := f.store.List()
	if err != nil {
		t.Fatal(err)
	}
	for _, record := range records {
		if record.Type == "tool_error" && record.Metadata["tool"] == "run" && record.Metadata["intent"] == "" {
			suppressed++
		}
	}
	if suppressed != 1 || len(f.events(t, runtime.ToolStartedEvent)) != 1 {
		t.Fatalf("want one call run and one suppressed: %d suppressed", suppressed)
	}
	told := delegateResults(coordinator)
	if len(told) != 1 || !strings.Contains(told[0], ` runs=1 abnormal=1 abnormal_runs=[`) || strings.Contains(told[0], "suppressed") {
		t.Fatalf("told %q", told)
	}
}

// Before delegate_runs, a delegate_result is as it was, and run.started does not name the field.
func TestNoDelegateRunsLeavesTheResultAsItWas(t *testing.T) {
	f := newRestartFixture(t)
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{runCommand("exit 9"), exitStep(0, false, "ok")}}
	engine := agentflow.Engine{Kernel: f.kernel, Artifacts: f.store, Leases: f.leases, Tools: tools.NewRuntime(),
		Factory: scripts{"coordinator": coordinator, "worker": worker}, NoDelegateRuns: true}
	if _, err := engine.Run(context.Background(), f.runsSpec(), agentflow.RunRequest{Goal: "go"}); err != nil {
		t.Fatal(err)
	}
	told := delegateResults(coordinator)
	if len(told) != 1 || strings.Contains(told[0], "runs=") || !strings.Contains(told[0], "exit_retryable=false summary= result_artifact=") {
		t.Fatalf("told %q", told)
	}
	if started := f.events(t, agentflow.RunStartedEvent); len(started) != 1 || started[0].Data[agentflow.DelegateRunsField] != "" {
		t.Fatalf("run.started %+v", started)
	}
}

// A gpu_entry's status declaration must name an option, a file name and a field.
func TestASpecsEntryStatusIsChecked(t *testing.T) {
	f := newRestartFixture(t)
	spec := f.runsSpec()
	entry := &capability.GPUEntry{Interpreter: "/env/bin/python", Script: "/code/trainrun.py",
		Status: &capability.EntryStatus{RunDirFlag: "--run-dir", File: "exit.json", Field: "status", Normal: []string{"ok"}}}
	spec.Agents[1].Capabilities.GPUEntry = entry
	spec.Agents[0].Capabilities.GPUEntry = entry
	if err := spec.Validate(); err != nil {
		t.Fatalf("a good declaration: %v", err)
	}
	bad := *entry
	bad.Status = &capability.EntryStatus{RunDirFlag: "--run-dir", File: "runs/exit.json", Field: "status"}
	spec.Agents[1].Capabilities.GPUEntry = &bad
	if err := spec.Validate(); err == nil || !strings.Contains(err.Error(), "agent worker: gpu_entry status: file") {
		t.Fatalf("a path for a file: %v", err)
	}
}
