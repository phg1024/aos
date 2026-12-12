package agentflow_test

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/runtime"
)

// overloaded is a model that answers 503 twice before it answers.
type overloaded struct{ calls int }

type unavailable struct{}

func (unavailable) Error() string   { return "503 Service Unavailable: unavailable (injected)" }
func (unavailable) Temporary() bool { return true }
func (unavailable) HTTPStatus() int { return 503 }

func (o *overloaded) CompleteJSON(_ context.Context, _ string, _ string, target any) error {
	o.calls++
	if o.calls <= 2 {
		return unavailable{}
	}
	raw, _ := json.Marshal(map[string]any{"action": exitWith(0, "done", false)})
	return json.Unmarshal(raw, target)
}

// The trace (trace.jsonl, and the stdout tracer that is aos.log) has a line
// for each failed model call, with its status, kind, attempt and backoff.
func TestFailedModelCallsReachTheTrace(t *testing.T) {
	f := newExitFixture(t, &overloaded{})
	var trace []agentflow.TraceEvent
	f.engine.Trace = func(ev agentflow.TraceEvent) { trace = append(trace, ev) }
	f.engine.BackendRetry = runtime.BackendRetryPolicy{Base: time.Millisecond, Max: 2 * time.Millisecond}
	if _, err := f.engine.Run(context.Background(), soloSpec(3), agentflow.RunRequest{Goal: "go"}); err != nil {
		t.Fatal(err)
	}
	var lines []string
	for _, ev := range trace {
		if ev.Kind == agentflow.ModelCallErrorTrace {
			if ev.AgentID != "solver" || ev.PID == "" {
				t.Errorf("unattributed: %+v", ev)
			}
			lines = append(lines, ev.Detail)
		}
	}
	if len(lines) != 2 {
		t.Fatalf("model_call_error lines: %q", lines)
	}
	for i, line := range lines {
		for _, want := range []string{"attempt=" + string(rune('1'+i)), "status=503", "kind=server_error", "retrying=true", "backoff=", "latency="} {
			if !strings.Contains(line, want) {
				t.Errorf("line %d lacks %q: %s", i, want, line)
			}
		}
	}
}

// A tool_result trace line names the tool_result artifact that holds the
// call's whole result.
func TestToolResultTraceNamesItsArtifact(t *testing.T) {
	f := newExitFixture(t, &sequenceCompleter{actions: []map[string]any{
		{"type": "tool", "tool_call": map[string]any{"name": "update_memory", "args": map[string]any{"section": "decisions", "key": "k", "content": "keep going"}}},
		exitWith(0, "done", false),
	}})
	var trace []agentflow.TraceEvent
	f.engine.Trace = func(ev agentflow.TraceEvent) { trace = append(trace, ev) }
	if _, err := f.engine.Run(context.Background(), soloSpec(4), agentflow.RunRequest{Goal: "go"}); err != nil {
		t.Fatal(err)
	}
	for _, ev := range trace {
		if ev.Kind != "tool_result" {
			continue
		}
		_, rest, ok := strings.Cut(ev.Detail, "artifact=")
		id, _, _ := strings.Cut(rest, " ")
		if !ok || id == "" {
			t.Fatalf("no artifact: %s", ev.Detail)
		}
		record, err := f.store.Metadata(id)
		if err != nil || record.Type != "tool_result" || record.ProducerPID != ev.PID {
			t.Fatalf("artifact %s: %+v %v", id, record, err)
		}
		return
	}
	t.Fatalf("no tool_result line: %+v", trace)
}
