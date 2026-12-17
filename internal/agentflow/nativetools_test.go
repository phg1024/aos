package agentflow_test

import (
	"context"
	"reflect"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/runtime"
)

// nativeCompleter offers native tools and answers each call with the next
// reply, keeping the tools and messages each call was sent.
type nativeCompleter struct {
	replies  []string
	tools    [][]runtime.ActionTool
	messages [][]runtime.Message
}

func (c *nativeCompleter) NativeTools() bool { return true }

func (c *nativeCompleter) CompleteJSON(context.Context, string, string, any) error { return nil }

func (c *nativeCompleter) CompleteMessages(ctx context.Context, messages []runtime.Message) (string, error) {
	c.tools = append(c.tools, runtime.ActionToolsFrom(ctx))
	c.messages = append(c.messages, messages)
	reply := c.replies[0]
	c.replies = c.replies[1:]
	return reply, nil
}

func nativeBackend(completer agentflow.JSONCompleter) agentflow.PromptBackend {
	return agentflow.PromptBackend{Completer: completer, Agent: agentflow.AgentSpec{ID: "worker",
		Capabilities: capability.Set{Tools: []string{"run", "read_file"}}}}
}

// With a completer that offers native tools, every call of a step, a repair
// included, carries the agent's tools: one per allowed tool, then the action
// types, the same list each time. The system prompt asks for a tool call, not
// the action JSON, and the repair asks for one too.
func TestNativeToolsStep(t *testing.T) {
	completer := &nativeCompleter{replies: []string{
		"Let me think about which file.",
		`{"action":{"type":"tool","tool_call":{"name":"read_file","args":{"path":"/w/a.txt"}}}}`,
		`{"action":{"type":"exit","exit_status":{"code":0,"reason":"done","retryable":false}}}`,
	}}
	backend := nativeBackend(completer)
	result, err := backend.Generate(context.Background(), runtime.GenerateRequest{})
	if err != nil || result.Action.ToolCall == nil || result.Action.ToolCall.Args["path"] != "/w/a.txt" {
		t.Fatalf("result %+v, err %v", result, err)
	}
	if len(completer.tools) != 2 {
		t.Fatalf("%d calls, want the reply and its repair", len(completer.tools))
	}
	repair := completer.messages[1][len(completer.messages[1])-1].Content
	if !strings.Contains(repair, "Call exactly one of your tools") {
		t.Fatalf("repair %q", repair)
	}
	if _, err := backend.Generate(context.Background(), runtime.GenerateRequest{}); err != nil {
		t.Fatal(err)
	}
	for _, tools := range completer.tools[1:] {
		if !reflect.DeepEqual(tools, completer.tools[0]) {
			t.Fatal("the tools changed between calls")
		}
	}
	var names []string
	for _, tool := range completer.tools[0] {
		names = append(names, tool.Name)
	}
	want := "read_file run search_memory read_memory update_memory read_artifact index_memory message wait exit send publish subscribe"
	if strings.Join(names, " ") != want {
		t.Fatalf("tools %s", strings.Join(names, " "))
	}
	read := completer.tools[0][0]
	// read_file(path, offset?, limit?), from its prompt line, and notes.
	if len(read.Params) != 4 || read.Params[0].Name != "path" || !read.Params[0].Required || read.Params[1].Name != "offset" || read.Params[1].Required || read.Params[3].Name != "notes" || read.Params[3].Required {
		t.Fatalf("read_file params %+v", read.Params)
	}
	system := completer.messages[0][0].Content
	if !strings.Contains(system, "Act by calling exactly one of your tools") || strings.Contains(system, "Return only JSON") || strings.Contains(system, "Valid examples") {
		t.Fatalf("native system prompt: %.300s", system)
	}
	plain := nativeBackend(&recordingMessages{})
	if text := plain.PromptMessages(runtime.GenerateRequest{})[0].Content; !strings.Contains(text, "Return only JSON") || strings.Contains(text, "Act by calling") {
		t.Fatalf("text-mode system prompt: %.300s", text)
	}
}

// recordingMessages is a completer without native tools.
type recordingMessages struct{}

func (recordingMessages) CompleteJSON(context.Context, string, string, any) error { return nil }
