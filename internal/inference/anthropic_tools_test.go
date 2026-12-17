package inference_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"aos/internal/inference"
	"aos/internal/runlog"
	"aos/internal/runtime"
)

var fixtureTools = []runtime.ActionTool{
	{Name: "read_file", Description: "read_file(path)", Params: []runtime.ActionParam{{Name: "path", Type: "string", Required: true}, {Name: "notes", Type: "string"}}},
	{Name: "message", Description: "Show the user a message.", Params: []runtime.ActionParam{{Name: "message", Type: "string", Required: true}, {Name: "notes", Type: "string"}}},
	{Name: "exit", Description: "End your task.", Params: []runtime.ActionParam{{Name: "code", Type: "integer", Required: true}, {Name: "reason", Type: "string", Required: true}, {Name: "retryable", Type: "boolean"}}},
}

const (
	readRecord    = `{"action":{"type":"tool","notes":"look first","tool_call":{"name":"read_file","args":{"path":"/w/a.txt"}}}}`
	messageRecord = `{"action":{"type":"message","message":"It says hello."}}`
)

// toolTranscript is a session in history form: the agent read a file, told the
// user what it said, and the user answered.
func toolTranscript() []runtime.Message {
	return []runtime.Message{
		{Role: "system", Content: "You are AOS."},
		{Role: "user", Content: "task header"},
		{Role: "assistant", Content: readRecord},
		{Role: "tool", Content: "[#3] read_file:hello"},
		{Role: "assistant", Content: messageRecord},
		{Role: "user", Content: "[#5] thanks"},
	}
}

func toolCtx() context.Context {
	return runtime.WithActionTools(context.Background(), fixtureTools)
}

// With native tools on, a step's call sends its tools with tool_choice auto and
// one call at most, and its history as tool calls and results: a tool's result
// is the turn after it; a message's result says it was shown, and the user's
// words follow as text. A call without tools, or with native tools off, is the
// text request it always was.
func TestNativeToolsRequest(t *testing.T) {
	s := newMessagesServer(t, messageReply([]map[string]any{textBlock("ok")}, nil))
	native := newAnthropic(t, s, testKey(t), func(c *inference.AnthropicConfig) { c.NativeTools = true })
	if !native.NativeTools() {
		t.Fatal("NativeTools should report the switch")
	}
	if _, err := native.CompleteMessages(toolCtx(), toolTranscript()); err != nil {
		t.Fatal(err)
	}
	var body struct {
		Tools      []inference.AnthropicTool `json:"tools"`
		ToolChoice map[string]any            `json:"tool_choice"`
		Messages   []struct {
			Role    string           `json:"role"`
			Content []map[string]any `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(s.raw[0], &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Tools) != 3 || body.Tools[0].Name != "read_file" || body.Tools[0].InputSchema.Required[0] != "path" || body.Tools[2].InputSchema.Properties["code"].Type != "integer" {
		t.Fatalf("tools %+v", body.Tools)
	}
	if body.ToolChoice["type"] != "auto" || body.ToolChoice["disable_parallel_tool_use"] != true {
		t.Fatalf("tool_choice %v", body.ToolChoice)
	}
	m := body.Messages
	if len(m) != 5 {
		t.Fatalf("%d turns: %s", len(m), s.raw[0])
	}
	use := m[1].Content[0]
	if m[1].Role != "assistant" || use["type"] != "tool_use" || use["id"] != "toolu_aos_1_0" || use["name"] != "read_file" ||
		use["input"].(map[string]any)["path"] != "/w/a.txt" || use["input"].(map[string]any)["notes"] != "look first" {
		t.Fatalf("tool call %v", m[1])
	}
	if len(m[2].Content) != 1 || m[2].Content[0]["type"] != "tool_result" || m[2].Content[0]["tool_use_id"] != "toolu_aos_1_0" || m[2].Content[0]["content"] != "[#3] read_file:hello" {
		t.Fatalf("tool result %v", m[2])
	}
	if m[3].Content[0]["name"] != "message" || m[3].Content[0]["input"].(map[string]any)["message"] != "It says hello." {
		t.Fatalf("message call %v", m[3])
	}
	if len(m[4].Content) != 2 || m[4].Content[0]["type"] != "tool_result" || m[4].Content[0]["content"] != "shown to the user" ||
		m[4].Content[1]["type"] != "text" || m[4].Content[1]["text"] != "[#5] thanks" {
		t.Fatalf("message result %v", m[4])
	}

	plain := newAnthropic(t, s, testKey(t), nil)
	for i, call := range []func() error{
		func() error { _, err := native.CompleteMessages(context.Background(), toolTranscript()); return err },
		func() error { _, err := plain.CompleteMessages(toolCtx(), toolTranscript()); return err },
	} {
		if err := call(); err != nil {
			t.Fatal(err)
		}
		raw := string(s.raw[1+i])
		if strings.Contains(raw, `"tools"`) || strings.Contains(raw, "tool_use") || !strings.Contains(raw, `"content":"`+strings.ReplaceAll(readRecord, `"`, `\"`)+`"`) {
			t.Fatalf("call %d should be a text request: %s", i, raw)
		}
	}
}

// A later step's request starts with the earlier one's bytes: the tools, the
// system prompt and every turn so far are unchanged, so the cache prefix holds.
// The ledger records the tools in the call's params, and RebuildRequestBody
// reproduces each body from the ledger.
func TestNativeToolsRequestIsAppendOnlyAndRebuilt(t *testing.T) {
	s := newMessagesServer(t, messageReply([]map[string]any{textBlock("ok")}, nil))
	backend := newAnthropic(t, s, testKey(t), func(c *inference.AnthropicConfig) { c.NativeTools = true })
	path, attach := withLedger(t)
	attach(backend)
	ctx := runtime.WithCallInfo(toolCtx(), runtime.CallInfo{PID: "pid-1"})
	first := toolTranscript()
	later := append(append([]runtime.Message(nil), first...),
		runtime.Message{Role: "assistant", Content: `{"action":{"type":"tool","tool_call":{"name":"read_file","args":{"path":"/w/b.txt"}}}}`},
		runtime.Message{Role: "tool", Content: "[#7] read_file:more"})
	for _, transcript := range [][]runtime.Message{first, later} {
		if _, err := backend.CompleteMessages(ctx, transcript); err != nil {
			t.Fatal(err)
		}
	}
	var a, b struct {
		Tools    json.RawMessage   `json:"tools"`
		System   string            `json:"system"`
		Messages []json.RawMessage `json:"messages"`
	}
	json.Unmarshal(s.raw[0], &a)
	json.Unmarshal(s.raw[1], &b)
	if string(a.Tools) != string(b.Tools) || a.System != b.System || len(b.Messages) != len(a.Messages)+2 {
		t.Fatalf("the tools or system changed between steps")
	}
	for i := range a.Messages {
		if string(a.Messages[i]) != string(b.Messages[i]) {
			t.Fatalf("turn %d changed:\n%s\n%s", i, a.Messages[i], b.Messages[i])
		}
	}
	prefix := string(s.raw[0])[:strings.Index(string(s.raw[0]), `"messages"`)]
	if !strings.HasPrefix(string(s.raw[1]), prefix) {
		t.Fatal("the body before the messages changed")
	}

	records, err := runlog.Read[inference.CallRecord](path)
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for i, record := range records {
		if record.Phase != inference.PhaseStart {
			continue
		}
		if len(record.Params.Tools) != 3 || record.Params.ToolChoice == nil {
			t.Fatalf("call %d params %+v", n, record.Params)
		}
		body, err := inference.RebuildRequestBody(record.Params, inference.RequestMessages(records, i))
		if err != nil {
			t.Fatal(err)
		}
		digest := sha256.Sum256(body)
		if hex.EncodeToString(digest[:]) != record.RequestSHA256 || string(body) != string(s.raw[n]) {
			t.Fatalf("call %d: the rebuilt body differs:\n%s\n%s", n, body, s.raw[n])
		}
		n++
	}
	if n != 2 {
		t.Fatalf("%d calls", n)
	}
}

// A reply's tool call is the action record it stands for, the text the ladder
// reads and the ledger records; text beside it is kept as reasoning. Streamed,
// the input arrives in pieces. Text alone that ended the turn is a message;
// tool-call markup written as text is left for the ladder.
func TestNativeToolsReply(t *testing.T) {
	cases := []struct {
		name   string
		stream bool
		reply  func(int, http.ResponseWriter)
		want   string
	}{
		{"tool call", false, messageReply([]map[string]any{
			textBlock("Let me look."),
			{"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": map[string]any{"path": "/w/a.txt", "notes": "plan: read", "limit": 200}},
		}, nil), `{"action":{"type":"tool","notes":"plan: read","tool_call":{"name":"read_file","args":{"limit":"200","path":"/w/a.txt"}}}}`},
		{"streamed exit", true, func(_ int, w http.ResponseWriter) {
			sse(w,
				map[string]any{"type": "message_start", "message": map[string]any{"model": "claude-sonnet-5-5", "usage": map[string]any{"input_tokens": 5}}},
				map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "thinking", "thinking": ""}},
				delta(0, "thinking_delta", "thinking", "done, so exit"),
				map[string]any{"type": "content_block_start", "index": 1, "content_block": map[string]any{"type": "tool_use", "id": "toolu_2", "name": "exit", "input": map[string]any{}}},
				delta(1, "input_json_delta", "partial_json", `{"code": 0, "rea`),
				delta(1, "input_json_delta", "partial_json", `son": "task complete"}`),
				map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "tool_use"}, "usage": map[string]any{"output_tokens": 30}},
				map[string]any{"type": "message_stop"})
		}, `{"action":{"type":"exit","exit_status":{"code":0,"reason":"task complete","retryable":false}}}`},
		{"text alone", false, messageReply([]map[string]any{textBlock("All done: the file says hello.")}, nil),
			`{"action":{"type":"message","message":"All done: the file says hello."}}`},
		{"markup as text", false, messageReply([]map[string]any{textBlock(`<invoke name="read_file">`)}, nil), `<invoke name="read_file">`},
	}
	for _, c := range cases {
		s := newMessagesServer(t, c.reply)
		backend := newAnthropic(t, s, testKey(t), func(config *inference.AnthropicConfig) {
			config.NativeTools, config.Stream = true, c.stream
		})
		path, attach := withLedger(t)
		attach(backend)
		reply, err := backend.CompleteMessages(toolCtx(), toolTranscript())
		if err != nil || reply != c.want {
			t.Fatalf("%s: reply %s, err %v", c.name, reply, err)
		}
		got := outcomes(t, path)
		if len(got) != 1 || got[0].Response != c.want {
			t.Fatalf("%s: outcome %+v", c.name, got)
		}
		if c.name == "tool call" && !strings.Contains(got[0].Reasoning, "Let me look.") {
			t.Fatalf("the text beside a tool call should be kept as reasoning: %q", got[0].Reasoning)
		}
	}
}

// With explicit breakpoints, the system prompt and the first turn, the task
// header, carry a cache breakpoint of their own beside the top-level one: three
// in all, in the same places at every step, so the bytes before the newest
// turns stay the same and the ledger rebuilds each body. Text and native turns
// alike; without them the system prompt is the plain string it was.
func TestExplicitBreakpoints(t *testing.T) {
	for _, native := range []bool{false, true} {
		s := newMessagesServer(t, messageReply([]map[string]any{textBlock("ok")}, nil))
		backend := newAnthropic(t, s, testKey(t), func(c *inference.AnthropicConfig) { c.ExplicitBreakpoints, c.NativeTools = true, native })
		path, attach := withLedger(t)
		attach(backend)
		ctx := runtime.WithCallInfo(toolCtx(), runtime.CallInfo{PID: "pid-1"})
		later := append(toolTranscript(), runtime.Message{Role: "assistant", Content: readRecord}, runtime.Message{Role: "tool", Content: "[#7] read_file:again"})
		for _, transcript := range [][]runtime.Message{toolTranscript(), later} {
			if _, err := backend.CompleteMessages(ctx, transcript); err != nil {
				t.Fatal(err)
			}
		}
		for i, raw := range s.raw {
			var body struct {
				System       []map[string]any  `json:"system"`
				CacheControl map[string]any    `json:"cache_control"`
				Messages     []json.RawMessage `json:"messages"`
			}
			if err := json.Unmarshal(raw, &body); err != nil {
				t.Fatalf("native=%v call %d: %v", native, i, err)
			}
			var first struct {
				Role    string           `json:"role"`
				Content []map[string]any `json:"content"`
			}
			json.Unmarshal(body.Messages[0], &first)
			if n := strings.Count(string(raw), `"cache_control"`); n != 3 || body.CacheControl["type"] != "ephemeral" ||
				len(body.System) != 1 || body.System[0]["text"] != "You are AOS." || body.System[0]["cache_control"] == nil ||
				first.Role != "user" || first.Content[len(first.Content)-1]["text"] != "task header" || first.Content[len(first.Content)-1]["cache_control"] == nil {
				t.Fatalf("native=%v call %d: %d breakpoints in %s", native, i, n, raw)
			}
		}
		head := string(s.raw[0])[:strings.Index(string(s.raw[0]), `"messages"`)]
		if !strings.HasPrefix(string(s.raw[1]), head) {
			t.Fatalf("native=%v: the body before the turns changed", native)
		}
		records, _ := runlog.Read[inference.CallRecord](path)
		n := 0
		for i, record := range records {
			if record.Phase != inference.PhaseStart {
				continue
			}
			body, err := inference.RebuildRequestBody(record.Params, inference.RequestMessages(records, i))
			if err != nil || !record.Params.ExplicitBreakpoints || string(body) != string(s.raw[n]) {
				t.Fatalf("native=%v call %d: rebuilt %s, err %v", native, n, body, err)
			}
			n++
		}
	}
	s := newMessagesServer(t, messageReply([]map[string]any{textBlock("ok")}, nil))
	if _, err := newAnthropic(t, s, testKey(t), nil).CompleteMessages(context.Background(), toolTranscript()); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(s.raw[0]), `"system":"You are AOS."`) || strings.Count(string(s.raw[0]), `"cache_control"`) != 1 {
		t.Fatalf("without explicit breakpoints: %s", s.raw[0])
	}
}
