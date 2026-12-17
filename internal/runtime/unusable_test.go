package runtime_test

import (
	"context"
	"strings"
	"testing"

	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// An unusable reply is dropped with a runtime notice and is not resent: the
// next step answers the notice. The event log says why.
func TestAnUnusableReplyIsDroppedWithANotice(t *testing.T) {
	for _, reason := range []string{runtime.ReplyMaxTokens, runtime.ReplyRepetition} {
		k, store, process := newCancelFixture(t)
		backend := &scriptedBackend{steps: []backendStep{{err: &runtime.UnusableReply{Reason: reason, Line: "<invoke_placeholder/>"}}}}
		r := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend}
		result, err := r.Run(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "write a big file"}})
		if err != nil || result.ExitStatus.Code != 0 {
			t.Fatalf("%s: result %+v, err %v", reason, result.ExitStatus, err)
		}
		if backend.index != 1 {
			t.Fatalf("%s: %d scripted calls, want the unusable one sent once", reason, backend.index)
		}
		notices := 0
		for _, message := range result.Session.Messages {
			if strings.Contains(message.Content, runtime.UnusableReplyNotice(reason)) {
				notices++
			}
			if strings.Contains(message.Content, "invoke_placeholder") {
				t.Fatalf("%s: the dropped reply reached the history: %q", reason, message.Content)
			}
		}
		if notices != 1 {
			t.Fatalf("%s: %d notices in %+v", reason, notices, result.Session.Messages)
		}
		events, _ := k.Events()
		found := false
		for _, event := range events {
			if event.Type == "model.reply_unusable" && event.Data["reason"] == reason && event.Data["in_a_row"] == "1" {
				found = true
			}
		}
		if !found {
			t.Fatalf("%s: no model.reply_unusable event", reason)
		}
	}
}

// A second unusable reply in a row ends the run, retryable, instead of
// spending the turn's steps on more of them.
func TestTwoUnusableRepliesInARowEndTheRun(t *testing.T) {
	k, store, process := newCancelFixture(t)
	cut := &runtime.UnusableReply{Reason: runtime.ReplyMaxTokens}
	backend := &scriptedBackend{steps: []backendStep{{err: cut}, {err: cut}, {err: cut}}}
	r := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend}
	result, _ := r.Run(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "go"}})
	if backend.index != 2 || result.ExitStatus.Code == 0 || !result.ExitStatus.Retryable || !strings.Contains(result.ExitStatus.Reason, "twice in a row") {
		t.Fatalf("calls %d, exit %+v", backend.index, result.ExitStatus)
	}
}

// A usable reply between two unusable ones resets the count.
func TestAUsableReplyResetsTheCount(t *testing.T) {
	k, store, process := newCancelFixture(t)
	cut := &runtime.UnusableReply{Reason: runtime.ReplyMaxTokens}
	backend := &scriptedBackend{steps: []backendStep{{err: cut}, {result: toolAction("run", map[string]string{"command": "true"})}, {err: cut}}}
	r := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend}
	result, err := r.Run(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "go"}})
	if err != nil || result.ExitStatus.Code != 0 || backend.index != 3 {
		t.Fatalf("calls %d, exit %+v, err %v", backend.index, result.ExitStatus, err)
	}
}

// A message action is recorded with its notes (action_history), then its text
// for the transcript; a replay of a record from before, or a frozen probe arm,
// records the text only.
func TestAMessageActionIsRecorded(t *testing.T) {
	say := runtime.GenerateResult{Action: runtime.GenerateAction{Type: "message", Notes: "answered", Message: "Hello."}}
	for _, c := range []struct {
		name string
		set  func(*runtime.AgentRuntime)
		want []string
	}{
		{"now", func(*runtime.AgentRuntime) {}, []string{`{"action":{"type":"message","notes":"answered","message":"Hello."}}`}},
		{"before action_history", func(r *runtime.AgentRuntime) { r.NoMessageRecords = true }, []string{"Hello."}},
		{"frozen arm", func(r *runtime.AgentRuntime) { r.Recall = runtime.RecallOff() }, []string{"Hello."}},
	} {
		k, store, process := newCancelFixture(t)
		r := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: &scriptedBackend{steps: []backendStep{{result: say}}}}
		c.set(r)
		result, err := r.RunWithOptions(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "hi"}}, runtime.RunOptions{StopOnAssistantMessage: true})
		if err != nil || !result.Yielded {
			t.Fatalf("%s: %+v %v", c.name, result, err)
		}
		var assistant []string
		for _, message := range result.Session.Messages {
			if message.Role == "assistant" {
				assistant = append(assistant, message.Content)
			}
		}
		if strings.Join(assistant, "\n") != strings.Join(c.want, "\n") {
			t.Fatalf("%s: assistant entries %q, want %q", c.name, assistant, c.want)
		}
		if got := runtime.WaitText(result.Session.Messages); got != "Hello." {
			t.Fatalf("%s: WaitText %q", c.name, got)
		}
	}
}

// An action salvaged from before a loop runs like any other, with an event
// and no notice.
func TestASalvagedActionIsRecordedWithoutANotice(t *testing.T) {
	k, store, process := newCancelFixture(t)
	exit := runtime.GenerateResult{Action: runtime.GenerateAction{Type: "exit", ExitStatus: &kernel.ExitStatus{Code: 0, Reason: "done"}}, Salvaged: runtime.ReplyRepetition}
	backend := &scriptedBackend{steps: []backendStep{{result: exit}}}
	r := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend}
	result, err := r.Run(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "go"}})
	if err != nil || result.ExitStatus.Code != 0 || result.ExitStatus.Reason != "done" {
		t.Fatalf("result %+v, err %v", result.ExitStatus, err)
	}
	for _, message := range result.Session.Messages {
		if strings.Contains(message.Content, runtime.UnusableReplyNotice(runtime.ReplyRepetition)) {
			t.Fatalf("a salvaged action got a notice: %+v", result.Session.Messages)
		}
	}
	events, _ := k.Events()
	salvaged, unusable := 0, 0
	for _, event := range events {
		switch event.Type {
		case "model.reply_salvaged":
			if event.Data["reason"] == runtime.ReplyRepetition {
				salvaged++
			}
		case "model.reply_unusable":
			unusable++
		}
	}
	if salvaged != 1 || unusable != 0 {
		t.Fatalf("events: %d salvaged, %d unusable", salvaged, unusable)
	}
}
