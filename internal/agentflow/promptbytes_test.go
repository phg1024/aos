package agentflow_test

import (
	"context"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
)

type messagesOnly struct{}

func (messagesOnly) CompleteJSON(context.Context, string, string, any) error { return nil }
func (messagesOnly) CompleteMessages(context.Context, []runtime.Message) (string, error) {
	return "", nil
}

// PromptBytes counts the whole prompt the completer gets, the system
// prompt with its tools and the task header included, not the history
// alone: a token compaction policy estimates from it.
func TestPromptBytesCountTheWholePrompt(t *testing.T) {
	request := runtime.GenerateRequest{
		Process: kernel.Process{PID: "pid-1", Metadata: map[string]string{"goal": "finish"}},
		History: []runtime.Message{{Role: "user", Content: "go", Seq: 1}, {Role: "assistant", Content: strings.Repeat("a", 900), Seq: 2}},
	}
	backend := agentflow.PromptBackend{
		Completer: messagesOnly{},
		Workflow:  agentflow.WorkflowSpec{Name: "w", EntryAgent: "solver"},
		Agent:     agentflow.AgentSpec{ID: "solver", SystemPrompt: "solve it", Capabilities: capability.Set{Tools: []string{"read_file", "write_file"}}},
	}
	want := 0
	for _, message := range backend.PromptMessages(request) {
		want += len(message.Role) + len(message.Content)
	}
	history := 0
	for _, message := range request.History {
		history += len(message.Role) + len(message.Content)
	}
	got := backend.PromptBytes(request)
	if got != want || got <= history+1000 {
		t.Fatalf("prompt bytes %d, the messages sent %d, the history %d", got, want, history)
	}
	// More tools, a longer system prompt: more bytes for the same history.
	backend.Agent.Capabilities.Tools = append(backend.Agent.Capabilities.Tools, "edit_file", "run", "search_memory")
	if more := backend.PromptBytes(request); more <= got {
		t.Fatalf("three more tools: %d bytes, was %d", more, got)
	}
}
