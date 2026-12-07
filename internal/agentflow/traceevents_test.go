package agentflow_test

import (
	"context"
	"path/filepath"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/runtime"
	"aos/internal/supervisor"
)

// A world tool's outcome trace names its tool.started intent, and a
// delegate_result names the event that started the child's run (its first
// spawn, even when a restart replaced it), so the trace joins the kernel
// log exactly. A call refused before any intent (edit_file, which the
// coordinator is not granted) names none; one whose tool failed after its
// intent (a write outside the mounts) names it.
func TestOutcomeTracesNameTheirKernelEvents(t *testing.T) {
	f := newRestartFixture(t)
	target := filepath.Join(f.workspace, "notes.txt")
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		toolStep("write_file", map[string]string{"path": target, "content": "one"}),
		toolStep("edit_file", map[string]string{"path": filepath.Join(f.workspace, "missing.txt"), "old_text": "a", "new_text": "b"}),
		toolStep("write_file", map[string]string{"path": "/elsewhere/notes.txt", "content": "two"}),
		delegateStep("worker"),
		exitStep(0, false, "coordinated"),
	}}
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		exitStep(1, true, "flaky dependency"),
		exitStep(0, false, "done after restart"),
	}}
	_, trace := f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 2, Within: "1m", Backoff: "0s"}, 8), scripts{"worker": worker, "coordinator": coordinator})

	intents := f.events(t, runtime.ToolStartedEvent)
	if len(intents) != 2 || intents[0].Data["tool"] != "write_file" || intents[1].Data["target"] != "/elsewhere/notes.txt" {
		t.Fatalf("intents %+v", intents)
	}
	var outcomes []agentflow.TraceEvent
	var starts []agentflow.TraceEvent
	var result *agentflow.TraceEvent
	for i, event := range trace {
		switch event.Kind {
		case "tool_call", "delegate":
			if event.KernelEvent != "" {
				t.Errorf("a %s trace names %s", event.Kind, event.KernelEvent)
			}
		case "tool_result", "tool_error":
			outcomes = append(outcomes, event)
		case "start":
			if event.AgentID == "worker" {
				starts = append(starts, event)
			}
		case "delegate_result":
			result = &trace[i]
		}
	}
	if len(outcomes) != 3 {
		t.Fatalf("outcome traces %+v", outcomes)
	}
	for i, want := range []string{intents[0].ID, "", intents[1].ID} {
		if outcomes[i].KernelEvent != want {
			t.Errorf("outcome %d (%s %s) names %q, want %q", i, outcomes[i].Kind, outcomes[i].Detail, outcomes[i].KernelEvent, want)
		}
	}
	if outcomes[0].Kind != "tool_result" || outcomes[1].Kind != "tool_error" || outcomes[2].Kind != "tool_error" {
		t.Fatalf("outcome kinds %s %s %s", outcomes[0].Kind, outcomes[1].Kind, outcomes[2].Kind)
	}
	spawned := f.events(t, "process.spawned")
	if len(starts) == 0 || result == nil {
		t.Fatalf("worker starts %+v, delegate_result %v", starts, result)
	}
	// The restart's successor answered; the edge still starts at the spawn.
	if strings.Contains(result.Detail, "pid="+starts[0].PID+" ") {
		t.Fatalf("no restart: %s", result.Detail)
	}
	first := starts[0].KernelEvent
	found := false
	for _, event := range spawned {
		found = found || event.ID == first && event.ProcessID == starts[0].PID
	}
	if !found || result.KernelEvent != first {
		t.Errorf("delegate_result names %q; the worker's first start is %q (a spawn: %t)", result.KernelEvent, first, found)
	}
}
