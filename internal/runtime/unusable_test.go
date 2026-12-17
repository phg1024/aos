package runtime_test

import (
	"context"
	"strings"
	"testing"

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
