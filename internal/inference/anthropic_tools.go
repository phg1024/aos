package inference

import (
	"bytes"
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"aos/internal/kernel"
	"aos/internal/runtime"
)

// Native tools (native_tools, a profile switch, off by default): the driver
// offers the agent's actions as Anthropic tools instead of asking for the
// action JSON in text. It does so only for a call marked with
// runtime.WithActionTools, and translates both ways, so that nothing above it
// changes:
//
//   - the request: an assistant turn that is one or more action records becomes
//     tool_use blocks, and the user turn after it opens with their
//     tool_result blocks. The translation is a pure function of the ledger's
//     messages and the call's params (anthropicRequestOf), so the ledger keeps
//     text turns and a replay rebuilds the same body;
//   - the reply: a tool_use block becomes the action record it stands for, the
//     reply text the ladder reads and the ledger records. Text written beside
//     a tool call is kept as reasoning. A reply of text alone that ended its
//     turn is a message action, unless it is tool-call markup, which the ladder
//     reads as before.
//
// tool_choice is auto, the only choice adaptive thinking allows, with
// disable_parallel_tool_use: at most one tool call, so at most one action, per
// reply. No thinking block is sent back, as in text mode.

// AnthropicTool is a tool definition as the Messages API takes it.
type AnthropicTool struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	InputSchema ToolInputSchema `json:"input_schema"`
}

// ToolInputSchema is a tool's input_schema: an object of named properties.
type ToolInputSchema struct {
	Type       string                  `json:"type"`
	Properties map[string]ToolProperty `json:"properties"`
	Required   []string                `json:"required,omitempty"`
}

// ToolProperty is one property of a ToolInputSchema.
type ToolProperty struct {
	Type        string `json:"type"`
	Description string `json:"description,omitempty"`
}

// ToolChoiceParam is the request's tool_choice.
type ToolChoiceParam struct {
	Type                   string `json:"type"`
	DisableParallelToolUse bool   `json:"disable_parallel_tool_use,omitempty"`
}

// nativeToolChoice is the tool_choice of every native-tools call.
var nativeToolChoice = ToolChoiceParam{Type: "auto", DisableParallelToolUse: true}

// toolName is the Messages API's rule for a tool's name.
var toolName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)

// anthropicToolsOf is the tools list for tools, in their order. Properties
// marshal with sorted keys, so the list is byte-stable for the same tools. A
// tool whose name the API would refuse is left out.
func anthropicToolsOf(tools []runtime.ActionTool) []AnthropicTool {
	out := make([]AnthropicTool, 0, len(tools))
	for _, tool := range tools {
		if !toolName.MatchString(tool.Name) {
			continue
		}
		schema := ToolInputSchema{Type: "object", Properties: map[string]ToolProperty{}}
		for _, param := range tool.Params {
			schema.Properties[param.Name] = ToolProperty{Type: param.Type, Description: param.Description}
			if param.Required {
				schema.Required = append(schema.Required, param.Name)
			}
		}
		out = append(out, AnthropicTool{Name: tool.Name, Description: tool.Description, InputSchema: schema})
	}
	return out
}

// contentBlock is one block of a native-tools turn: text, tool_use or
// tool_result.
type contentBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
	ToolUseID string          `json:"tool_use_id,omitempty"`
	Content   string          `json:"content,omitempty"`
	// CacheControl is a breakpoint on the block (ExplicitBreakpoints).
	CacheControl *CacheControlParam `json:"cache_control,omitempty"`
}

// toolMessage is a turn of a native-tools request.
type toolMessage struct {
	Role    string         `json:"role"`
	Content []contentBlock `json:"content"`
}

// toolUse is an action record as a tool call.
type toolUse struct {
	name, actionType string
	input            json.RawMessage
}

// toolMessagesOf translates a wire transcript (wireMessages' turns, without
// the system prompt) into native-tools turns. Each tool_use takes the id
// toolu_aos_<turn>_<n>, from its place in the transcript, so a turn's blocks
// never change as later turns are added. The user turn after tool calls opens
// with one tool_result per call, in order: for an action the agent's next turn
// waits on (a tool, a delegation, mail), the last result is that turn's text;
// for one shown to the user or ending the task (message, wait, exit) the result
// says so and the turn's text follows it as text. Earlier results in a turn of
// several calls are "done".
func toolMessagesOf(wire []chatMessage) []toolMessage {
	out := make([]toolMessage, 0, len(wire))
	var pending []string
	var lastType string
	for i, message := range wire {
		if message.Role == "assistant" {
			uses, ok := toolUsesOf(message.Content)
			if !ok {
				out = append(out, toolMessage{Role: "assistant", Content: []contentBlock{{Type: "text", Text: message.Content}}})
				pending = nil
				continue
			}
			blocks := make([]contentBlock, 0, len(uses))
			pending = pending[:0]
			for n, use := range uses {
				id := fmt.Sprintf("toolu_aos_%d_%d", i, n)
				blocks = append(blocks, contentBlock{Type: "tool_use", ID: id, Name: use.name, Input: use.input})
				pending = append(pending, id)
				lastType = use.actionType
			}
			out = append(out, toolMessage{Role: "assistant", Content: blocks})
			continue
		}
		var blocks []contentBlock
		for n, id := range pending {
			result := "done"
			if n == len(pending)-1 {
				result = resultOf(lastType, message.Content)
			}
			blocks = append(blocks, contentBlock{Type: "tool_result", ToolUseID: id, Content: result})
		}
		if len(pending) == 0 || !resultCarriesTurn(lastType) {
			blocks = append(blocks, contentBlock{Type: "text", Text: message.Content})
		}
		pending = nil
		out = append(out, toolMessage{Role: message.Role, Content: blocks})
	}
	return out
}

// resultCarriesTurn is whether the turn after an action of this type is that
// action's result, as against words that follow it.
func resultCarriesTurn(actionType string) bool {
	switch actionType {
	case "message", "wait", "exit":
		return false
	}
	return true
}

// resultOf is the tool_result of the last call before a turn.
func resultOf(actionType, turn string) string {
	switch actionType {
	case "message":
		return "shown to the user"
	case "wait":
		return "shown to the user; what came in while you waited follows"
	case "exit":
		return "your task ended; what came after follows"
	}
	return turn
}

// toolUsesOf reads an assistant turn made of action records, one or several
// joined with blank lines (an action record holds no line break), as tool
// calls; ok is false for any other turn.
func toolUsesOf(content string) ([]toolUse, bool) {
	var uses []toolUse
	for _, part := range strings.Split(content, "\n\n") {
		use, ok := toolUseOf(strings.TrimSpace(part))
		if !ok {
			return nil, false
		}
		uses = append(uses, use)
	}
	return uses, len(uses) > 0
}

// toolUseOf is one action record as a tool call: the tool's name, and its
// input, which marshals with sorted keys. Empty values are left out.
func toolUseOf(record string) (toolUse, bool) {
	if !runtime.IsActionRecord(record) {
		return toolUse{}, false
	}
	var result runtime.GenerateResult
	if err := json.Unmarshal([]byte(record), &result); err != nil {
		return toolUse{}, false
	}
	action := result.Action
	input := map[string]any{}
	put := func(key, value string) {
		if value != "" {
			input[key] = value
		}
	}
	name := action.Type
	switch action.Type {
	case "tool":
		if action.ToolCall == nil {
			return toolUse{}, false
		}
		name = action.ToolCall.Name
		for key, value := range action.ToolCall.Args {
			input[key] = value
		}
		put("artifacts", action.ToolCall.Artifacts)
	case "message", "wait":
		put("message", action.Message)
	case "exit":
		status := action.ExitStatus
		if status == nil {
			status = &kernel.ExitStatus{}
		}
		input["code"], input["reason"], input["retryable"] = status.Code, status.Reason, status.Retryable
	case "delegate":
		if action.Delegate == nil {
			return toolUse{}, false
		}
		put("agent_id", action.Delegate.AgentID)
		put("goal", action.Delegate.Goal)
		put("artifacts", action.Delegate.Artifacts)
		put("write_paths", action.Delegate.WritePaths)
		put("assignment", action.Delegate.Assignment)
	case "send":
		if action.Send == nil {
			return toolUse{}, false
		}
		put("to", action.Send.To)
		put("body", action.Send.Body)
		put("artifacts", action.Send.Artifacts)
	case "publish":
		if action.Publish == nil {
			return toolUse{}, false
		}
		put("topic", action.Publish.Topic)
		put("body", action.Publish.Body)
	case "subscribe":
		if action.Subscribe == nil {
			return toolUse{}, false
		}
		put("topic", action.Subscribe.Topic)
	default:
		return toolUse{}, false
	}
	if !toolName.MatchString(name) {
		return toolUse{}, false
	}
	put("notes", action.Notes)
	encoded, err := marshalCompact(input)
	if err != nil {
		return toolUse{}, false
	}
	return toolUse{name: name, actionType: action.Type, input: encoded}, true
}

// marshalCompact is json.Marshal without HTML escaping, as ActionRecord writes.
func marshalCompact(value any) (json.RawMessage, error) {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return nil, err
	}
	return json.RawMessage(bytes.TrimSpace(buffer.Bytes())), nil
}

// actionOfToolCall is the action record a tool call stands for: an action
// type's own tool, or else a call of the agent's tool of that name, every
// input but notes its args, as strings.
func actionOfToolCall(name string, input json.RawMessage) (string, error) {
	fields := map[string]json.RawMessage{}
	if len(bytes.TrimSpace(input)) > 0 {
		if err := json.Unmarshal(input, &fields); err != nil {
			return "", fmt.Errorf("%w: tool %q input: %v", ErrMalformedModelResponse, name, err)
		}
	}
	str := func(key string) string { return inputString(fields[key]) }
	action := runtime.GenerateAction{Type: name, Notes: str("notes")}
	switch name {
	case "message", "wait":
		action.Message = str("message")
	case "exit":
		status := &kernel.ExitStatus{Reason: str("reason")}
		if code, err := strconv.Atoi(str("code")); err == nil {
			status.Code = code
		}
		status.Retryable = str("retryable") == "true"
		action.ExitStatus = status
	case "delegate":
		action.Delegate = &runtime.DelegateCall{AgentID: str("agent_id"), Goal: str("goal"), Artifacts: str("artifacts"),
			WritePaths: str("write_paths"), Assignment: str("assignment")}
	case "send":
		action.Send = &runtime.SendCall{To: str("to"), Body: str("body"), Artifacts: str("artifacts")}
	case "publish":
		action.Publish = &runtime.PublishCall{Topic: str("topic"), Body: str("body")}
	case "subscribe":
		action.Subscribe = &runtime.SubscribeCall{Topic: str("topic")}
	default:
		action.Type = "tool"
		call := &runtime.ToolCall{Name: name}
		for key, value := range fields {
			if key == "notes" {
				continue
			}
			if call.Args == nil {
				call.Args = map[string]string{}
			}
			call.Args[key] = inputString(value)
		}
		action.ToolCall = call
	}
	return runtime.ActionRecord(action), nil
}

// inputString is a tool input value as an AOS arg: a string as it is, null as
// empty, anything else as its JSON text (60, true, a list).
func inputString(value json.RawMessage) string {
	value = bytes.TrimSpace(value)
	if len(value) == 0 || string(value) == "null" {
		return ""
	}
	var text string
	if json.Unmarshal(value, &text) == nil {
		return text
	}
	return string(value)
}

// nativeReplyText is the reply text of a native-tools call: the first tool
// call's action record, with the text beside it kept as reasoning; text alone
// that ended the turn as a message action, unless it is tool-call markup; else
// the text as it came.
func nativeReplyText(reply *anthropicReply, calls []contentBlock, stop string) error {
	text := strings.TrimSpace(reply.text)
	if len(calls) > 0 {
		record, err := actionOfToolCall(calls[0].Name, calls[0].Input)
		if err != nil {
			return err
		}
		if text != "" {
			reply.reasoning = strings.TrimSpace(strings.Join([]string{reply.reasoning, text}, "\n"))
		}
		reply.text = record
		return nil
	}
	if stop == "end_turn" && text != "" && !runtime.ToolCallMarkup(text) {
		reply.text = runtime.ActionRecord(runtime.GenerateAction{Type: "message", Message: text})
	}
	return nil
}

// NativeToolsEnv turns native tools on for the environment's backend, as a
// profile's native_tools does: "1" for on.
const NativeToolsEnv = "AOS_LLM_NATIVE_TOOLS"
