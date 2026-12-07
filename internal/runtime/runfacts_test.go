package runtime

import (
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"aos/internal/artifact"
	"aos/internal/kernel"
	"aos/internal/tools"
)

type factsWorld struct {
	store *artifact.Store
	k     *kernel.Kernel
}

func newFactsWorld(t *testing.T) factsWorld {
	t.Helper()
	root := t.TempDir()
	store, err := artifact.New(filepath.Join(root, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	k, err := kernel.New(filepath.Join(root, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	return factsWorld{store: store, k: k}
}

// outcome records a run call of pid as the runtime does: its intent, then its outcome artifact.
func (w factsWorld) outcome(t *testing.T, pid, kind, target string, payload any) artifact.Artifact {
	t.Helper()
	event, err := w.k.RecordEvent(pid, ToolStartedEvent, map[string]string{"tool": "run", "target": target})
	if err != nil {
		t.Fatal(err)
	}
	record, err := w.store.CreateJSON(kind, pid, payload, nil, outcomeMetadata("run", event.ID))
	if err != nil {
		t.Fatal(err)
	}
	return record
}

func ran(command, code string, entry *tools.EntryOutcome) tools.Result {
	return tools.Result{Tool: "run", Output: map[string]string{"command": command, "exit_code": code}, Timing: &tools.RunTiming{ExecMS: 124400}, Entry: entry}
}

// Which run outcomes are abnormal: an entry status the declaration does not call normal, whatever the exit
// code; else a non-zero exit (-1 for a signal); and every error, cancel and interrupt.
func TestRunOutcomes(t *testing.T) {
	w := newFactsWorld(t)
	for _, test := range []struct {
		name     string
		kind     string
		payload  any
		abnormal bool
		outcome  string
	}{
		{"exit 0", "tool_result", ran("true", "0", nil), false, "exit 0"},
		{"exit 9", "tool_result", ran("trainrun", "9", nil), true, "exit 9"},
		{"a signal", "tool_result", ran("sleep 9", "-1", nil), true, "exit -1"},
		{"killed behind a pipe", "tool_result", ran("trainrun | tail", "0", &tools.EntryOutcome{Status: "killed"}), true, "status killed (exit 0)"},
		{"a planned timeout", "tool_result", ran("trainrun", "5", &tools.EntryOutcome{Status: "timeout"}), true, "status timeout (exit 5)"},
		{"ok behind a failing filter", "tool_result", ran("trainrun | tail", "1", &tools.EntryOutcome{Status: "ok", Normal: true}), false, "status ok (exit 1)"},
		{"no status, exit 0", "tool_result", ran("trainrun | tail", "0", &tools.EntryOutcome{Status: tools.EntryStatusNone}), false, "exit 0, status none"},
		{"no status, exit 1", "tool_result", ran("trainrun", "1", &tools.EntryOutcome{Status: tools.EntryStatusNone}), true, "exit 1, status none"},
		{"a timeout", "tool_error", map[string]any{"tool": "run", "error": "command execution timed out after 10m0s"}, true, "error: command execution timed out after 10m0s"},
		{"cancelled", ToolCancelledType, map[string]any{"tool": "run", "reason": "time budget exceeded"}, true, "cancelled: time budget exceeded"},
		{"interrupted", ToolInterruptedType, map[string]string{"tool": "run", "pid": "p-old", "target": "trainrun"}, true, "interrupted: the process died during the call"},
	} {
		record := w.outcome(t, "p-1", test.kind, "the intent's command", test.payload)
		events, _ := w.k.Events()
		byID := map[string]kernel.Event{}
		for _, event := range events {
			byID[event.ID] = event
		}
		fact, abnormal, err := RunOutcome(w.store, record, byID)
		if err != nil || abnormal != test.abnormal || fact.Outcome != test.outcome || fact.Event != record.Metadata["intent"] || fact.Artifact != record.ID {
			t.Errorf("%s: %+v abnormal=%t err=%v", test.name, fact, abnormal, err)
		}
	}
}

// CollectRunFacts counts the run calls of the processes named, from the mark on, and keeps the abnormal ones;
// a delegate_result shows the newest eight, each one line of at most 200 bytes.
func TestCollectedRunFacts(t *testing.T) {
	w := newFactsWorld(t)
	w.outcome(t, "p-1", "tool_result", "", ran("before the mark", "9", nil))
	from, err := w.store.NextID()
	if err != nil {
		t.Fatal(err)
	}
	w.outcome(t, "p-other", "tool_result", "", ran("another process", "9", nil))
	w.outcome(t, "p-1", "tool_result", "", ran("true", "0", nil))
	if _, err := w.store.CreateJSON("tool_result", "p-1", ran("read_file", "9", nil), nil, map[string]string{"tool": "read_file"}); err != nil {
		t.Fatal(err)
	}
	// A repeat the runtime suppressed never started: its tool_error has no intent.
	if _, err := w.store.CreateJSON("tool_error", "p-1", map[string]string{"tool": "run", "error": "repeated unsuccessful tool call suppressed"}, nil, map[string]string{"tool": "run"}); err != nil {
		t.Fatal(err)
	}
	long := strings.Repeat("x", 300) + "\nsecond line"
	for i := 0; i < 10; i++ {
		w.outcome(t, "p-2", "tool_result", "", ran(fmt.Sprintf("run %d %s", i, long), "9", nil))
	}
	facts, err := CollectRunFacts(w.store, w.k, map[string]bool{"p-1": true, "p-2": true}, from)
	if err != nil {
		t.Fatal(err)
	}
	if facts.Runs != 11 || len(facts.Abnormal) != 10 || !strings.HasPrefix(facts.Abnormal[0].Command, "run 0 ") {
		t.Fatalf("facts %d runs, %d abnormal: %+v", facts.Runs, len(facts.Abnormal), facts.Abnormal)
	}
	field := facts.field()
	if !strings.HasPrefix(field, " runs=11 abnormal=10 abnormal_runs=[recorded by the runtime, not the agent's report: +2 earlier, all in the delegate_result record; ") {
		t.Fatalf("field %q", field)
	}
	if strings.Contains(field, "run 1 ") || !strings.Contains(field, "run 2 ") || !strings.Contains(field, "run 9 ") || strings.Contains(field, "\n") {
		t.Fatalf("the newest eight, on one line: %q", field)
	}
	for _, fact := range facts.Abnormal {
		if line := fact.line(); len(line) > maxRunFactBytes || !strings.Contains(line, "pid=p-2: exit 9 after 124s:") {
			t.Fatalf("line %d bytes: %q", len(line), line)
		}
	}
	clean, err := CollectRunFacts(w.store, w.k, map[string]bool{"p-none": true}, from)
	if err != nil || clean.field() != " runs=0 abnormal=0" {
		t.Fatalf("no runs: %+v %v", clean, err)
	}
	if (*RunFacts)(nil).field() != "" {
		t.Fatal("no facts say nothing")
	}
}
