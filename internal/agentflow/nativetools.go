package agentflow

import (
	"strings"

	"aos/internal/runtime"
)

// NativeToolsCompleter is a completer that can offer the agent's actions as
// the provider's native tools (native_tools): when NativeTools is true, a step
// marks its calls with runtime.WithActionTools, the system prompt asks for a
// tool call instead of the action JSON, and the driver turns the call back into
// the action JSON, so the ladder, the ledger and replay read it as before.
type NativeToolsCompleter interface {
	NativeTools() bool
}

// native is whether this step's calls offer native tools.
func (b PromptBackend) native() bool {
	completer, ok := b.Completer.(NativeToolsCompleter)
	return ok && completer.NativeTools()
}

// notesParam is on every action tool: the agent's working memory, as the notes
// of the action JSON.
var notesParam = runtime.ActionParam{Name: "notes", Type: "string",
	Description: "Your working memory for this step: a few short lines holding the plan, what is done, and the next step. Kept after this step; your hidden reasoning is not."}

// actionTools are the native tools of this agent: one per allowed tool, its
// parameters and description from its system prompt line (toolLines), then
// one per action type. The list depends only on the agent and the workflow, so
// it is byte-stable across a process's steps and the cache prefix holds.
func (b PromptBackend) actionTools() []runtime.ActionTool {
	var tools []runtime.ActionTool
	for _, line := range b.toolLines() {
		tool := toolFromLine(line)
		if runtime.IsActionToolName(tool.Name) {
			// An action type's tool takes the name; none of the AOS tools
			// is named so.
			continue
		}
		tools = append(tools, tool)
	}
	str := func(name, description string, required bool) runtime.ActionParam {
		return runtime.ActionParam{Name: name, Type: "string", Description: description, Required: required}
	}
	tools = append(tools,
		runtime.ActionTool{Name: "message", Description: "Show the user a message: output they asked for, or a short status update worth seeing. Not for scratch work.",
			Params: []runtime.ActionParam{str("message", "The text the user sees.", true), notesParam}},
		runtime.ActionTool{Name: "wait", Description: "Wait for the user or mailbox input before acting further. Put what you need in message: the user sees it, not your notes.",
			Params: []runtime.ActionParam{str("message", "What you need, as the user sees it.", true), notesParam}},
		runtime.ActionTool{Name: "exit", Description: "End your task: it is complete, or blocked.",
			Params: []runtime.ActionParam{{Name: "code", Type: "integer", Description: "0 when the task is complete, non-zero when it is not.", Required: true},
				str("reason", "Why you are ending, in one line.", true),
				{Name: "retryable", Type: "boolean", Description: "Whether running the task again could succeed."}, notesParam}},
	)
	if len(b.Agent.AllowedAgents) > 0 {
		params := []runtime.ActionParam{str("agent_id", "One of the allowed agents.", true), str("goal", "The task you hand it.", true)}
		if b.delegatesWithHandles() {
			params = append(params, str("artifacts", "Comma-separated IDs of artifacts you may read, which that process may then read from its first step.", false))
		}
		tools = append(tools, runtime.ActionTool{Name: "delegate", Description: "Hand a task to one of the allowed agents (" + strings.Join(sortedStrings(b.Agent.AllowedAgents), ", ") + ") and wait for its result.",
			Params: append(params, notesParam)})
	}
	tools = append(tools,
		runtime.ActionTool{Name: "send", Description: "Send a message to another agent's mailbox; only when collaboration needs it.",
			Params: []runtime.ActionParam{str("to", "The agent or pid to send to.", true), str("body", "The message.", true), notesParam}},
		runtime.ActionTool{Name: "publish", Description: "Publish a message on a topic; only when collaboration needs it.",
			Params: []runtime.ActionParam{str("topic", "The topic.", true), str("body", "The message.", true), notesParam}},
		runtime.ActionTool{Name: "subscribe", Description: "Subscribe to a topic; only when collaboration needs it.",
			Params: []runtime.ActionParam{str("topic", "The topic.", true), notesParam}},
	)
	return tools
}

// toolFromLine reads a tool's system prompt line, "name(a, b?, c | d) (what it
// does)": its parameters are the names in the first parentheses, each a
// string, required unless marked ? or one of alternatives (|). The whole line
// is the description.
func toolFromLine(line string) runtime.ActionTool {
	tool := runtime.ActionTool{Name: line, Description: line}
	open := strings.IndexByte(line, '(')
	if open < 0 {
		return tool
	}
	tool.Name = line[:open]
	end := strings.IndexByte(line[open:], ')')
	if end < 0 {
		return tool
	}
	args := line[open+1 : open+end]
	alternatives := strings.Contains(args, "|")
	for _, arg := range strings.FieldsFunc(args, func(r rune) bool { return r == ',' || r == '|' }) {
		name := strings.TrimSpace(arg)
		optional := strings.HasSuffix(name, "?")
		name = strings.TrimSuffix(name, "?")
		if name == "" {
			continue
		}
		tool.Params = append(tool.Params, runtime.ActionParam{Name: name, Type: "string", Required: !optional && !alternatives})
	}
	tool.Params = append(tool.Params, notesParam)
	return tool
}
