package agentflow_test

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/kernel"
	"aos/internal/runtime"
)

const (
	waitRecord    = `{"action":{"type":"wait","notes":"unclear ask","message":"What do you want me to do?"}}`
	messageRecord = `{"action":{"type":"message","notes":"answered from memory","message":"I can't see the model name."}}`
	toolRecord    = `{"action":{"type":"tool","notes":"look first","tool_call":{"name":"list_dir","args":{"path":"/w"}}}}`
)

// A session's history shaped as the runtime writes it: a wait and a message
// with their records and texts, a tool call, a message from before message
// records (text only), and a turn of tool-call markup a fallback once took as
// a message.
func sessionHistory() []runtime.Message {
	return []runtime.Message{
		{Role: "user", Content: "hm", Seq: 1},
		{Role: "assistant", Content: waitRecord, Seq: 2},
		{Role: "assistant", Content: "What do you want me to do?", Seq: 3},
		{Role: "user", Content: "which model is this?", Seq: 4},
		{Role: "assistant", Content: messageRecord, Seq: 5},
		{Role: "assistant", Content: "I can't see the model name.", Seq: 6},
		{Role: "user", Content: "list the workdir", Seq: 7},
		{Role: "assistant", Content: toolRecord, Seq: 8},
		{Role: "tool", Content: "list_dir:map[entries:]", Seq: 9},
		{Role: "assistant", Content: "It is empty.", Seq: 10},
		{Role: "user", Content: "write a page", Seq: 11},
		{Role: "assistant", Content: "\n<invoke_placeholder/>\n\n\n<invoke_placeholder/>", Seq: 12},
		{Role: "user", Content: "where is the page?", Seq: 13},
	}
}

func turnsBackend() agentflow.PromptBackend {
	return agentflow.PromptBackend{Workflow: agentflow.WorkflowSpec{Name: "w", EntryAgent: "a"}, Agent: agentflow.AgentSpec{ID: "a", SystemPrompt: "Work."}}
}

func historyRequest(history []runtime.Message) runtime.GenerateRequest {
	return runtime.GenerateRequest{Process: kernel.Process{PID: "pid-1", Role: "a"}, History: history}
}

// The agent's turns are shown in action form: no turn of its own is prose, a
// text its record carries is not shown twice, a text from before message
// records becomes its message action, and the markup turn is left out.
func TestPromptShowsTheAgentsTurnsAsActions(t *testing.T) {
	messages := turnsBackend().PromptMessages(historyRequest(sessionHistory()))[2:]
	var assistant []string
	for _, message := range messages {
		if message.Role == "assistant" {
			assistant = append(assistant, message.Content)
		}
		if strings.Contains(message.Content, "invoke_placeholder") {
			t.Fatalf("the markup turn reached the prompt: %q", message.Content)
		}
	}
	want := []string{waitRecord, messageRecord, toolRecord, `{"action":{"type":"message","message":"It is empty."}}`}
	if !reflect.DeepEqual(assistant, want) {
		t.Fatalf("assistant turns:\n%s\nwant:\n%s", strings.Join(assistant, "\n"), strings.Join(want, "\n"))
	}
	for _, turn := range assistant {
		var record runtime.GenerateResult
		if err := json.Unmarshal([]byte(turn), &record); err != nil || record.Action.Type == "" {
			t.Fatalf("not an action: %q", turn)
		}
	}
	users := 0
	for _, message := range messages {
		if message.Role == "user" && strings.HasPrefix(message.Content, "[#") {
			users++
		}
	}
	if users != 6 {
		t.Fatalf("%d numbered user turns, want every one kept: %+v", users, messages)
	}
}

// Each step's prompt only appends to the one before, so the cached prefix
// holds from step to step.
func TestActionHistoryKeepsThePromptAppendOnly(t *testing.T) {
	history := sessionHistory()
	backend := turnsBackend()
	var last []runtime.Message
	for n := 1; n <= len(history); n++ {
		if history[n-1].Role == "assistant" {
			continue // a step's prompt ends in a turn that is not the agent's
		}
		prompt := backend.PromptMessages(historyRequest(history[:n]))
		if len(prompt) < len(last) || (len(last) > 0 && !reflect.DeepEqual(prompt[:len(last)], last)) {
			t.Fatalf("the prompt at %d entries does not extend the one before:\n%+v\n%+v", n, last, prompt)
		}
		last = prompt
	}
}

// A replay of a record from before action_history, and a frozen probe arm,
// show the history as it is.
func TestActionHistoryOffShowsTheHistoryAsItIs(t *testing.T) {
	history := sessionHistory()
	legacy := turnsBackend()
	legacy.NoActionHistory = true
	frozen := turnsBackend()
	frozen.Recall = runtime.RecallOff()
	for _, backend := range []agentflow.PromptBackend{legacy, frozen} {
		var assistant []string
		for _, message := range backend.PromptMessages(historyRequest(history))[2:] {
			if message.Role == "assistant" {
				assistant = append(assistant, message.Content)
			}
		}
		if len(assistant) != 7 || assistant[1] != "What do you want me to do?" || assistant[5] != "It is empty." {
			t.Fatalf("assistant turns %q", assistant)
		}
	}
}

// rawPrompt captures the single-prompt form's user prompt.
type rawPrompt struct{ user string }

func (r *rawPrompt) CompleteJSON(context.Context, string, string, any) error { return nil }
func (r *rawPrompt) CompleteText(_ context.Context, _, user string) (string, error) {
	r.user = user
	return `{"action":{"type":"exit","exit_status":{"code":0}}}`, nil
}

// The single-prompt form shows the history the same way.
func TestRawPromptShowsTheAgentsTurnsAsActions(t *testing.T) {
	completer := &rawPrompt{}
	backend := turnsBackend()
	backend.Completer = completer
	if _, err := backend.Generate(context.Background(), historyRequest(sessionHistory())); err != nil {
		t.Fatal(err)
	}
	var prompt struct {
		History []struct{ Role, Content string } `json:"history"`
	}
	body := completer.user[strings.Index(completer.user, "{") : strings.LastIndex(completer.user, "}")+1]
	if err := json.Unmarshal([]byte(body), &prompt); err != nil {
		t.Fatalf("%v: %s", err, completer.user)
	}
	var assistant []string
	for _, message := range prompt.History {
		if message.Role == "assistant" {
			assistant = append(assistant, message.Content)
		}
	}
	if len(assistant) != 4 || assistant[3] != `{"action":{"type":"message","message":"It is empty."}}` {
		t.Fatalf("assistant turns %q", assistant)
	}
}
