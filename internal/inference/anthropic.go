package inference

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"aos/internal/runlog"
	"aos/internal/runtime"
)

// APIAnthropicMessages marks a call recorded in the Anthropic Messages
// format (RequestParams.API).
const APIAnthropicMessages = "anthropic-messages"

const (
	// anthropicVersion is the API version every request sends. On it a
	// request with temperature, top_p or top_k is a 400, so none is sent.
	anthropicVersion        = "2026-10-21"
	defaultAnthropicBaseURL = "https://api.anthropic.com"
	defaultAnthropicModel   = "claude-sonnet-5-5"
	// DefaultAnthropicMaxTokens is max_tokens where the profile sets none.
	// The API requires the field, and adaptive thinking counts toward it, so
	// it must hold the thinking and the action together: a write_file of a
	// 20 KB page after thinking ran past 16,000. The 5.x models take up to
	// 128K; 64,000 holds a large action with room to think, at half the cost
	// of a runaway reply at 128K (a looping one the repeat guard stops). The
	// call's HTTP timeout still bounds it, and a token budget lowers it to
	// what is left. A profile's max_tokens overrides it; a run records the
	// value it sent, so a replay uses that, not this.
	DefaultAnthropicMaxTokens = 64000
	// fallbackBeta enables fallbacks: "default", which re-serves a declined
	// request on another model inside the same call.
	fallbackBeta = "server-side-fallback-2026-07-01"
	// errorBodyLimit is how much of an error reply is read.
	errorBodyLimit = 64 << 10
)

// fallbackModels are the models that take fallbacks: "default".
var fallbackModels = map[string]bool{
	"claude-fable-5-1":  true,
	"claude-opus-5-5":   true,
	"claude-opus-5":     true,
	"claude-sonnet-5-5": true,
}

// ErrModelRefused is a reply that stopped with stop_reason "refusal".
var ErrModelRefused = errors.New("model declined the request")

// ErrUnsupportedReasoning refuses a call whose agent sets a reasoning mode
// the driver cannot send.
var ErrUnsupportedReasoning = errors.New("reasoning setting not supported by this driver")

// ThinkingParam is the Anthropic request's thinking field.
type ThinkingParam struct {
	Type    string `json:"type"`
	Display string `json:"display,omitempty"`
}

// CacheControlParam is a cache_control: the request's top-level one, which
// places the cache breakpoint on the last cacheable block, or a block's own
// (explicit breakpoints).
type CacheControlParam struct {
	Type string `json:"type"`
}

// AnthropicConfig configures AnthropicBackend. APIKey is the key itself,
// read by the caller from the variable a profile names; it is sent only
// as the x-api-key header and never recorded.
type AnthropicConfig struct {
	BaseURL      string
	Model        string
	APIKey       string
	SystemPrompt string
	Timeout      time.Duration
	// MaxTokens is max_tokens; 0 means DefaultAnthropicMaxTokens.
	MaxTokens     int
	HTTPClient    *http.Client
	OnStreamEvent func(StreamEvent)
	// Stream asks for a streamed reply even without OnStreamEvent, as a
	// replay of a streamed run must.
	Stream bool
	// Replayer, when set, answers every call instead of the server.
	Replayer Replayer
	// Slots, when set, limits the calls in flight (SlotLimiter).
	Slots *SlotLimiter
	// NativeTools offers an agent step's actions as native tools
	// (native_tools; see anthropic_tools.go).
	NativeTools bool
	// ExplicitBreakpoints puts a cache breakpoint on the system prompt and
	// on the first turn, the task header, besides the top-level one on the
	// last block: a change later in the prompt, such as a resumed process's
	// first call, still reads those from the cache. A replay sets it as the
	// ledger's calls did.
	ExplicitBreakpoints bool
}

// AnthropicBackend is the driver for the Anthropic Messages API
// (POST /v1/messages), the counterpart of VLLMBackend for the runtime and
// agentflow.
//
// A transcript maps onto the API so: leading system messages become the
// top-level system field, every other role is user unless it is
// assistant, and consecutive turns of one role are joined into one. The
// reply is the text blocks; thinking blocks are kept apart, sent to
// OnStreamEvent as thinking and recorded as the call's reasoning, and never
// parsed as the action or sent back. Since no thinking block is replayed,
// AOS's compaction cannot trip the API's history-editing check.
//
// Every request asks for adaptive thinking with summarized display, puts a
// top-level cache_control breakpoint on the prompt, and, for the models
// that take it, fallbacks: "default"; the ledger records the model that
// answered. temperature and top_p are never sent, so a profile's are
// ignored, as is its thinking_budget.
//
// Retries: none here. Each call is one request, and its error goes to the
// runtime's BackendRetryPolicy, the only retry layer, so every attempt is a
// backend.retry event and a ledger line. The error says whether it is
// temporary (a 429 or 529 is; a 400, 401, 404 or refusal is not), and the
// runtime retries only a temporary one, after the server's retry-after
// when it sent one.
type AnthropicBackend struct {
	baseURL       string
	model         string
	apiKey        string
	client        *http.Client
	system        string
	maxTokens     int
	onStreamEvent func(StreamEvent)
	stream        bool
	replayer      Replayer
	calls         *callRecorder
	prompts       promptEstimator
	slots         *SlotLimiter
	nativeTools   bool
	breakpoints   bool

	usageMu sync.Mutex
	usage   TokenUsage
}

// NewAnthropicBackend builds the driver, with the Anthropic API's base URL
// and claude-sonnet-5-5 where config names none.
func NewAnthropicBackend(config AnthropicConfig) *AnthropicBackend {
	timeout := config.Timeout
	if timeout == 0 {
		timeout = 30 * time.Second
	}
	system := config.SystemPrompt
	if system == "" {
		system = "You are an AOS backend. Return only JSON matching the GenerateResult schema."
	}
	client := config.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: timeout}
	}
	maxTokens := config.MaxTokens
	if maxTokens <= 0 {
		maxTokens = DefaultAnthropicMaxTokens
	}
	return &AnthropicBackend{
		baseURL:       normalizeBaseURL(firstNonEmpty(config.BaseURL, defaultAnthropicBaseURL)),
		model:         firstNonEmpty(config.Model, defaultAnthropicModel),
		apiKey:        config.APIKey,
		system:        system,
		client:        client,
		maxTokens:     maxTokens,
		onStreamEvent: config.OnStreamEvent,
		stream:        config.Stream || config.OnStreamEvent != nil,
		replayer:      config.Replayer,
		slots:         config.Slots,
		nativeTools:   config.NativeTools,
		breakpoints:   config.ExplicitBreakpoints,
	}
}

// NativeTools is whether the driver offers an agent step's actions as native
// tools (agentflow.NativeToolsCompleter).
func (b *AnthropicBackend) NativeTools() bool { return b.nativeTools }

// SetCallLog makes the backend append a start and an outcome line to log
// for every call.
func (b *AnthropicBackend) SetCallLog(log *runlog.Log) {
	b.calls = &callRecorder{log: log, last: map[string]previousCall{}}
}

// Usage returns the token totals so far.
func (b *AnthropicBackend) Usage() TokenUsage {
	b.usageMu.Lock()
	defer b.usageMu.Unlock()
	return b.usage
}

func (b *AnthropicBackend) recordUsage(usage callUsage) {
	b.usageMu.Lock()
	defer b.usageMu.Unlock()
	b.usage.Requests++
	b.usage.PromptTokens += usage.prompt
	b.usage.CompletionTokens += usage.completion
	b.usage.CachedTokens += usage.cached
	b.usage.CacheCreationTokens += usage.cacheWrite
}

func (b *AnthropicBackend) Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	content, err := b.complete(ctx, processMessages(b.system, request))
	if err != nil {
		return runtime.GenerateResult{}, err
	}
	result, err := normalizeGenerateResult(extractTrailingJSONObject(content))
	if err != nil {
		return runtime.GenerateResult{}, ErrMalformedModelResponse
	}
	return result, nil
}

func (b *AnthropicBackend) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, target any) error {
	content, err := b.CompleteText(ctx, systemPrompt, userPrompt)
	if err != nil {
		return err
	}
	if err := json.Unmarshal([]byte(extractTrailingJSONObject(content)), target); err != nil {
		return ErrMalformedModelResponse
	}
	return nil
}

func (b *AnthropicBackend) CompleteText(ctx context.Context, systemPrompt, userPrompt string) (string, error) {
	return b.complete(ctx, []chatMessage{{Role: "system", Content: systemPrompt}, {Role: "user", Content: userPrompt}})
}

// CompleteMessages sends a whole chat transcript, mapped as the type's
// comment says.
func (b *AnthropicBackend) CompleteMessages(ctx context.Context, messages []runtime.Message) (string, error) {
	chat := make([]chatMessage, 0, len(messages))
	for _, message := range messages {
		chat = append(chat, chatMessage{Role: message.Role, Content: message.Content})
	}
	return b.complete(ctx, chat)
}

// anthropicRequest is the Messages API request body.
type anthropicRequest struct {
	Model     string `json:"model"`
	MaxTokens int    `json:"max_tokens"`
	// System is the system prompt: a string, or a text block with a cache
	// breakpoint (ExplicitBreakpoints). Nil when there is none.
	System any `json:"system,omitempty"`
	// Messages is the turns: []chatMessage, or []toolMessage for a
	// native-tools call.
	Messages     any                `json:"messages"`
	Tools        []AnthropicTool    `json:"tools,omitempty"`
	ToolChoice   *ToolChoiceParam   `json:"tool_choice,omitempty"`
	Thinking     *ThinkingParam     `json:"thinking,omitempty"`
	CacheControl *CacheControlParam `json:"cache_control,omitempty"`
	Fallbacks    string             `json:"fallbacks,omitempty"`
	Stream       bool               `json:"stream,omitempty"`
}

// anthropicRequestOf is the body for params and messages as the ledger
// holds them: a leading system message, then the turns.
func anthropicRequestOf(params RequestParams, messages []chatMessage) anthropicRequest {
	request := anthropicRequest{
		Model:        params.Model,
		MaxTokens:    params.MaxTokens,
		Thinking:     params.Thinking,
		CacheControl: params.CacheControl,
		Fallbacks:    params.Fallbacks,
		Stream:       params.Stream,
	}
	turns, system := messages, ""
	if len(messages) > 0 && messages[0].Role == "system" {
		system, turns = messages[0].Content, messages[1:]
	}
	if turns == nil {
		turns = []chatMessage{}
	}
	breakpoint := &CacheControlParam{Type: "ephemeral"}
	if system != "" {
		request.System = system
		if params.ExplicitBreakpoints {
			request.System = []contentBlock{{Type: "text", Text: system, CacheControl: breakpoint}}
		}
	}
	request.Messages = turns
	switch {
	case params.Tools != nil:
		tooled := toolMessagesOf(turns)
		if params.ExplicitBreakpoints && len(tooled) > 0 {
			first := tooled[0].Content
			first[len(first)-1].CacheControl = breakpoint
		}
		request.Tools, request.ToolChoice, request.Messages = params.Tools, params.ToolChoice, tooled
	case params.ExplicitBreakpoints && len(turns) > 0:
		marked := make([]any, len(turns))
		for i, turn := range turns {
			marked[i] = turn
		}
		marked[0] = toolMessage{Role: turns[0].Role, Content: []contentBlock{{Type: "text", Text: turns[0].Content, CacheControl: breakpoint}}}
		request.Messages = marked
	}
	return request
}

// wireMessages maps a transcript onto the Messages API's turns, keeping
// the system prompt first: leading system messages joined into one, any
// later system message sent as user text, every other role but assistant
// as user, empty or blank messages dropped, and consecutive turns of one role
// joined with a blank line. It refuses a transcript that does not start
// with a user turn or that ends with an assistant one, which the API would
// reject.
func wireMessages(messages []chatMessage) ([]chatMessage, error) {
	return wireTurns("anthropic", messages)
}

// wireTurns is wireMessages for the API name names in its errors.
func wireTurns(name string, messages []chatMessage) ([]chatMessage, error) {
	var system []string
	i := 0
	for ; i < len(messages) && messages[i].Role == "system"; i++ {
		if strings.TrimSpace(messages[i].Content) != "" {
			system = append(system, messages[i].Content)
		}
	}
	var wire []chatMessage
	if len(system) > 0 {
		wire = append(wire, chatMessage{Role: "system", Content: strings.Join(system, "\n\n")})
	}
	turns := 0
	for _, message := range messages[i:] {
		if strings.TrimSpace(message.Content) == "" {
			// The API refuses a text block of only whitespace.
			continue
		}
		role := "user"
		if message.Role == "assistant" {
			role = "assistant"
		}
		if turns > 0 && wire[len(wire)-1].Role == role {
			wire[len(wire)-1].Content += "\n\n" + message.Content
			continue
		}
		if turns == 0 && role != "user" {
			return nil, errors.New(name + ": a transcript must start with a user turn")
		}
		wire = append(wire, chatMessage{Role: role, Content: message.Content})
		turns++
	}
	switch {
	case turns == 0:
		return nil, errors.New(name + ": a transcript needs a user turn")
	case wire[len(wire)-1].Role == "assistant":
		return nil, errors.New(name + ": a transcript may not end with an assistant turn (a prefill, which the API refuses)")
	}
	return wire, nil
}

func (b *AnthropicBackend) params() RequestParams {
	params := RequestParams{
		API:          APIAnthropicMessages,
		Model:        b.model,
		MaxTokens:    b.maxTokens,
		Stream:       b.stream,
		Thinking:     &ThinkingParam{Type: "adaptive", Display: "summarized"},
		CacheControl: &CacheControlParam{Type: "ephemeral"},

		ExplicitBreakpoints: b.breakpoints,
	}
	if fallbackModels[b.model] {
		params.Fallbacks = "default"
	}
	return params
}

func (b *AnthropicBackend) complete(ctx context.Context, messages []chatMessage) (string, error) {
	wire, err := wireMessages(messages)
	if err != nil {
		return "", err
	}
	params := b.params()
	info, _ := runtime.CallInfoFrom(ctx)
	if info.Reasoning != "" {
		// The Messages API has no chat template; refusing says so rather
		// than run the agent with its thinking on.
		return "", fmt.Errorf("%w: reasoning %q is a chat-completions setting; the Anthropic Messages driver cannot send it", ErrUnsupportedReasoning, info.Reasoning)
	}
	if tools := runtime.ActionToolsFrom(ctx); b.nativeTools && len(tools) > 0 {
		choice := nativeToolChoice
		params.Tools, params.ToolChoice = anthropicToolsOf(tools), &choice
	}
	// What is left of the caller's token budget, less the prompt.
	if params.MaxTokens, err = b.prompts.replyCap(info, wire, params.MaxTokens); err != nil {
		return "", err
	}
	payload := anthropicRequestOf(params, wire)
	admission, err := b.slots.Acquire(ctx)
	if err != nil {
		return "", err
	}
	pending := b.calls.start(ctx, b.baseURL, payload, params, wire, admission)
	started := time.Now()
	reply, err := b.send(ctx, payload)
	model := firstNonEmpty(reply.model, payload.Model)
	// Released after the outcome line, and even if writing it panics.
	func() {
		defer b.slots.Release(pending.seq)
		b.calls.outcome(pending, b.baseURL, model, reply.usage, time.Since(started), reply.timing.since(started), reply.text, reply.reasoning, reply.stop, err)
	}()
	if info.Meter != nil && reply.counted {
		info.Meter.Add(reply.usage.prompt + reply.usage.completion)
		if !info.Repair {
			info.Meter.SetPrompt(reply.usage.prompt)
		}
	}
	if reply.counted {
		b.prompts.observe(info.PID, wire, reply.usage.prompt)
	}
	return reply.text, err
}

// anthropicReply is one call's result as the ledger records it.
type anthropicReply struct {
	text, reasoning string
	model           string
	usage           callUsage
	// counted is whether the server reported usage.
	counted bool
	timing  replyTiming
	// stop is the stop_reason, or runtime.ReplyRepetition where the driver
	// stopped the stream itself.
	stop string
	// calls are the reply's tool_use blocks, for a native-tools call.
	calls []contentBlock
}

type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
}

// counts is the usage in the ledger's terms: input_tokens excludes the
// cached and cache-written tokens, which the ledger's prompt includes.
func (u anthropicUsage) counts() callUsage {
	return callUsage{
		prompt:     u.InputTokens + u.CacheReadInputTokens + u.CacheCreationInputTokens,
		completion: u.OutputTokens,
		cached:     u.CacheReadInputTokens,
		cacheWrite: u.CacheCreationInputTokens,
	}
}

type anthropicBlock struct {
	Type     string          `json:"type"`
	Text     string          `json:"text"`
	Thinking string          `json:"thinking"`
	ID       string          `json:"id"`
	Name     string          `json:"name"`
	Input    json.RawMessage `json:"input"`
}

type stopDetails struct {
	Category    string `json:"category"`
	Explanation string `json:"explanation"`
}

type anthropicResponse struct {
	Model       string           `json:"model"`
	Content     []anthropicBlock `json:"content"`
	StopReason  string           `json:"stop_reason"`
	StopDetails *stopDetails     `json:"stop_details"`
	Usage       anthropicUsage   `json:"usage"`
}

// AnthropicError is an error reply from the Messages API: its status, the
// error type and message it gave, and the request id and retry-after
// headers when sent. It holds nothing from the request.
type AnthropicError struct {
	StatusCode int
	Status     string
	Type       string
	Message    string
	RequestID  string
	RetryAfter string
	// Wait is RetryAfter read as a duration (or retry-after-ms), zero when
	// neither was sent or readable.
	Wait time.Duration
}

func (e *AnthropicError) Error() string {
	text := "anthropic request failed: " + e.Status
	if e.Type != "" {
		text += ": " + e.Type
	}
	if e.Message != "" {
		text += ": " + e.Message
	}
	var notes []string
	if e.RetryAfter != "" {
		notes = append(notes, "retry-after "+e.RetryAfter)
	}
	if e.RequestID != "" {
		notes = append(notes, "request-id "+e.RequestID)
	}
	if len(notes) > 0 {
		text += " (" + strings.Join(notes, ", ") + ")"
	}
	return text
}

// Temporary reports whether the same request may succeed later: a timeout,
// a conflict, a rate limit (429), a server error or an overload (529), but
// not a prompt over the context window (temporaryFailure). The runtime
// retries only a temporary error (runtime.BackendError).
func (e *AnthropicError) Temporary() bool { return temporaryFailure(e.StatusCode, e.Type, e.Message) }

// RetryWait is the wait the server asked for.
func (e *AnthropicError) RetryWait() time.Duration { return e.Wait }

// HTTPStatus is the API's status (runtime.BackendStatus).
func (e *AnthropicError) HTTPStatus() int { return e.StatusCode }

// OverContextWindow reports whether the server refused the prompt as over
// the model's context window (runtime.ContextOverflow).
func (e *AnthropicError) OverContextWindow() bool { return overContextWindow(e.Type, e.Message) }

// send makes the call's one request.
func (b *AnthropicBackend) send(ctx context.Context, payload anthropicRequest) (anthropicReply, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return anthropicReply{}, err
	}
	if b.replayer != nil {
		recorded, err := b.replayer.Reply(ctx, body)
		if err != nil {
			return anthropicReply{text: recorded.Content}, err
		}
		reply := anthropicReply{text: recorded.Content, reasoning: recorded.Reasoning, counted: true,
			usage: callUsage{prompt: recorded.PromptTokens, completion: recorded.CompletionTokens, cached: recorded.CachedTokens, cacheWrite: recorded.CacheCreationTokens}}
		b.recordUsage(reply.usage)
		return reply, nil
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, b.baseURL+"/v1/messages", bytes.NewReader(body))
	if err != nil {
		return anthropicReply{}, err
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("anthropic-version", anthropicVersion)
	if b.apiKey != "" {
		request.Header.Set("x-api-key", b.apiKey)
	}
	if payload.Fallbacks != "" {
		request.Header.Set("anthropic-beta", fallbackBeta)
	}
	if payload.Stream {
		request.Header.Set("Accept", "text/event-stream")
	}
	response, err := b.client.Do(request)
	if err != nil {
		return anthropicReply{}, err
	}
	defer response.Body.Close()
	if response.StatusCode >= 400 {
		return anthropicReply{}, readAnthropicError(response)
	}
	var reply anthropicReply
	var stop string
	var details *stopDetails
	if payload.Stream {
		reply, stop, details, err = b.readStream(response.Body)
	} else {
		var parsed anthropicResponse
		if err := json.NewDecoder(response.Body).Decode(&parsed); err != nil {
			return anthropicReply{}, fmt.Errorf("%w: %v", ErrMalformedModelResponse, err)
		}
		reply = anthropicReply{model: parsed.Model, usage: parsed.Usage.counts(), counted: true}
		var reasoning []string
		for _, block := range parsed.Content {
			switch block.Type {
			case "text":
				reply.text += block.Text
			case "thinking":
				if block.Thinking != "" {
					reasoning = append(reasoning, block.Thinking)
				}
			case "tool_use":
				reply.calls = append(reply.calls, contentBlock{Type: "tool_use", ID: block.ID, Name: block.Name, Input: block.Input})
			}
		}
		reply.reasoning = strings.Join(reasoning, "\n")
		stop, details = parsed.StopReason, parsed.StopDetails
		if line, repeated := repeatedLine(reply.text); repeated {
			stop, err = runtime.ReplyRepetition, &runtime.UnusableReply{Reason: runtime.ReplyRepetition, Line: line}
		}
	}
	reply.stop = stop
	reply.timing.headers(response.Header)
	if err != nil {
		// A stream cut short is not a completed request: as with the
		// chat-completions driver, its usage is not counted.
		reply.usage, reply.counted = callUsage{}, false
		return reply, err
	}
	if reply.counted {
		b.recordUsage(reply.usage)
	}
	if stop == "refusal" {
		return reply, refusal(details)
	}
	if payload.Tools != nil {
		if err := nativeReplyText(&reply, reply.calls, stop); err != nil {
			return reply, err
		}
	}
	// A reply cut off at max_tokens is not repaired (runtime.UnusableReply).
	return reply, unusableStop(stop)
}

func refusal(details *stopDetails) error {
	if details == nil {
		return &refusalError{text: ErrModelRefused.Error()}
	}
	return &refusalError{text: fmt.Sprintf("%s: category %q: %s", ErrModelRefused, details.Category, details.Explanation)}
}

func readAnthropicError(response *http.Response) error {
	failure := &AnthropicError{
		StatusCode: response.StatusCode,
		Status:     response.Status,
		RequestID:  response.Header.Get("request-id"),
		RetryAfter: response.Header.Get("retry-after"),
		Wait:       parseRetryAfter(response.Header, time.Now()),
	}
	raw, _ := io.ReadAll(io.LimitReader(response.Body, errorBodyLimit))
	var parsed struct {
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if json.Unmarshal(raw, &parsed) == nil {
		failure.Type, failure.Message = parsed.Error.Type, parsed.Error.Message
	}
	return failure
}

// streamEvent is the union of the Messages API's server-sent events, as
// far as this driver reads them.
type streamEvent struct {
	Type    string `json:"type"`
	Index   int    `json:"index"`
	Message *struct {
		Model string         `json:"model"`
		Usage anthropicUsage `json:"usage"`
	} `json:"message"`
	ContentBlock *anthropicBlock `json:"content_block"`
	Delta        *struct {
		Type        string       `json:"type"`
		Text        string       `json:"text"`
		Thinking    string       `json:"thinking"`
		PartialJSON string       `json:"partial_json"`
		StopReason  string       `json:"stop_reason"`
		StopDetails *stopDetails `json:"stop_details"`
	} `json:"delta"`
	Usage *anthropicUsage `json:"usage"`
	Error *struct {
		Type    string `json:"type"`
		Message string `json:"message"`
	} `json:"error"`
}

// readStream reads a streamed reply to its message_stop: text deltas are
// the reply and thinking deltas the reasoning, each passed on as it comes.
func (b *AnthropicBackend) readStream(body io.Reader) (anthropicReply, string, *stopDetails, error) {
	var reply anthropicReply
	var text, reasoning strings.Builder
	var usage anthropicUsage
	var stop string
	var details *stopDetails
	var guard runtime.RepeatGuard
	// inputs are the tool_use blocks' input JSON as it streams, by block index.
	inputs := map[int]*strings.Builder{}
	var callIndex []int
	finish := func(err error) (anthropicReply, string, *stopDetails, error) {
		reply.text, reply.reasoning, reply.usage = text.String(), reasoning.String(), usage.counts()
		for n, index := range callIndex {
			if input := strings.TrimSpace(inputs[index].String()); input != "" {
				reply.calls[n].Input = json.RawMessage(input)
			}
		}
		return reply, stop, details, err
	}
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, 64<<10), 8<<20)
	for scanner.Scan() {
		data, ok := strings.CutPrefix(scanner.Text(), "data: ")
		if !ok {
			continue
		}
		var event streamEvent
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			continue
		}
		switch event.Type {
		case "message_start":
			if event.Message != nil {
				reply.model, usage, reply.counted = event.Message.Model, event.Message.Usage, true
			}
		case "content_block_start":
			if event.ContentBlock != nil && event.ContentBlock.Type == "thinking" && reasoning.Len() > 0 {
				reasoning.WriteString("\n")
			}
			if block := event.ContentBlock; block != nil && block.Type == "tool_use" {
				reply.calls = append(reply.calls, contentBlock{Type: "tool_use", ID: block.ID, Name: block.Name, Input: json.RawMessage("{}")})
				inputs[event.Index] = &strings.Builder{}
				callIndex = append(callIndex, event.Index)
			}
		case "content_block_delta":
			if event.Delta == nil {
				continue
			}
			switch event.Delta.Type {
			case "text_delta":
				reply.timing.token()
				b.emit(StreamEvent{Kind: StreamContent, Text: event.Delta.Text})
				text.WriteString(event.Delta.Text)
				if line, repeated := guard.Feed(event.Delta.Text); repeated {
					// Stop reading: the caller closes the body, which ends
					// the request, so the loop costs no more tokens.
					stop = runtime.ReplyRepetition
					b.emit(StreamEvent{Kind: StreamDone})
					return finish(&runtime.UnusableReply{Reason: runtime.ReplyRepetition, Line: line})
				}
			case "input_json_delta":
				if input, ok := inputs[event.Index]; ok {
					reply.timing.token()
					input.WriteString(event.Delta.PartialJSON)
				}
			case "thinking_delta":
				reply.timing.token()
				b.emit(StreamEvent{Kind: StreamThinking, Text: event.Delta.Thinking})
				reasoning.WriteString(event.Delta.Thinking)
			}
		case "message_delta":
			if event.Delta != nil && event.Delta.StopReason != "" {
				stop, details = event.Delta.StopReason, event.Delta.StopDetails
			}
			if event.Usage != nil {
				// Counts here are cumulative; a zero means not repeated.
				usage.OutputTokens = event.Usage.OutputTokens
				usage.InputTokens = max(usage.InputTokens, event.Usage.InputTokens)
				usage.CacheReadInputTokens = max(usage.CacheReadInputTokens, event.Usage.CacheReadInputTokens)
				usage.CacheCreationInputTokens = max(usage.CacheCreationInputTokens, event.Usage.CacheCreationInputTokens)
				reply.counted = true
			}
		case "error":
			failure := &AnthropicError{Status: "stream error"}
			if event.Error != nil {
				failure.Type, failure.Message = event.Error.Type, event.Error.Message
			}
			return finish(failure)
		case "message_stop":
			b.emit(StreamEvent{Kind: StreamDone})
			return finish(nil)
		}
	}
	if err := scanner.Err(); err != nil {
		return finish(err)
	}
	return finish(fmt.Errorf("%w: the stream ended before message_stop", ErrMalformedModelResponse))
}

// emit passes a stream event to OnStreamEvent, if set.
func (b *AnthropicBackend) emit(event StreamEvent) {
	if b.onStreamEvent != nil {
		b.onStreamEvent(event)
	}
}
