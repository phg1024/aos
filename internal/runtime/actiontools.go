package runtime

import (
	"context"
	"strings"
)

// ActionTool is one thing an agent can do, described for a driver that offers
// the agent's actions as the provider's native tools (Anthropic tool use)
// instead of asking for the action JSON in text. Its name is a tool's for one of
// the agent's tools, else an action type (ActionToolNames). A driver turns a
// call of it back into the action JSON (ActionRecord), so what the runtime
// reads, records and replays is the same either way.
type ActionTool struct {
	Name        string
	Description string
	Params      []ActionParam
}

// ActionParam is one parameter of an ActionTool. Type is "string", "integer"
// or "boolean".
type ActionParam struct {
	Name        string
	Description string
	Type        string
	Required    bool
}

// ActionToolNames are the action types offered as tools of their own; any
// other tool name is one of the agent's tools (action type "tool").
var ActionToolNames = []string{"message", "wait", "exit", "delegate", "send", "publish", "subscribe"}

// IsActionToolName reports whether name is an action type's tool.
func IsActionToolName(name string) bool {
	for _, action := range ActionToolNames {
		if name == action {
			return true
		}
	}
	return false
}

// toolCallMarkupTags are the tags of a model's own tool-call syntax, which it
// sometimes writes as text in place of an AOS action.
var toolCallMarkupTags = []string{"<invoke", "</invoke>", "<parameter name=", "<function_calls", "</function_calls>", "<invoke_placeholder", "<tool_call>", "<tool_use"}

// ToolCallMarkup reports whether a reply is, or opens with, markup rather than
// words for the user: it starts with a tag, or holds a model's tool-call tags.
// Such a reply is never shown to the user as a message, nor kept as the
// agent's turn.
func ToolCallMarkup(text string) bool {
	if len(text) > 1 && text[0] == '<' && (text[1] == '/' || text[1] == '!' || ('a' <= text[1] && text[1] <= 'z') || ('A' <= text[1] && text[1] <= 'Z')) {
		return true
	}
	lower := strings.ToLower(text)
	for _, tag := range toolCallMarkupTags {
		if strings.Contains(lower, tag) {
			return true
		}
	}
	return false
}

type actionToolsKey struct{}

// WithActionTools marks a call as one whose reply may be a native tool call
// of tools: a driver that offers native tools sends them, and turns the call
// back into an action record. Every call of a step carries them, a repair
// call included.
func WithActionTools(ctx context.Context, tools []ActionTool) context.Context {
	return context.WithValue(ctx, actionToolsKey{}, tools)
}

// ActionToolsFrom returns the tools WithActionTools set, if any.
func ActionToolsFrom(ctx context.Context) []ActionTool {
	tools, _ := ctx.Value(actionToolsKey{}).([]ActionTool)
	return tools
}
