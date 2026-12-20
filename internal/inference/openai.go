package inference

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"aos/internal/runlog"
	"aos/internal/runtime"
)

// APIOpenAIResponses marks a call recorded in the OpenAI Responses format
// (RequestParams.API).
const APIOpenAIResponses = "openai-responses"

const (
	defaultOpenAIBaseURL = "https://api.openai.com"
	// DefaultOpenAIMaxTokens is max_output_tokens where the profile sets
	// none, as DefaultAnthropicMaxTokens: reasoning counts toward it, so it
	// holds the reasoning and a large action together, and it bounds a
	// runaway reply below the models' 128K. A token budget lowers it to
	// what is left; a run records the value it sent.
	DefaultOpenAIMaxTokens = 64000
	// openAIMinOutputTokens is the smallest max_output_tokens the API takes.
	openAIMinOutputTokens = 16
)

// OpenAIKeyEnv is where the openai kind reads its key when the environment
// selects it; a profile names its own in api_key_env.
const OpenAIKeyEnv = "OPENAI_API_KEY"

// OpenAIReasoningParam is the Responses request's reasoning field.
type OpenAIReasoningParam struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

// OpenAI reasoning efforts (reasoning.effort), lowest first.
var openAIEfforts = []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}

// ValidOpenAIEffort reports whether effort is one the API names.
func ValidOpenAIEffort(effort string) bool {
	for _, known := range openAIEfforts {
		if effort == known {
			return true
		}
	}
	return false
}

// noEffortNone are the models whose documentation says they refuse effort
// "none": an agent with reasoning off gets their lowest, "low", there.
var noEffortNone = map[string]bool{
	"gpt-6.3-astra": true,
	"gpt-6.2-sol":   true,
	"gpt-6.1-sol":   true,
}

// OpenAIConfig configures OpenAIBackend. APIKey is the key itself, read by
// the caller from the variable a profile names; it is sent only as the
// Authorization header and never recorded.
type OpenAIConfig struct {
	BaseURL      string
	Model        string
	APIKey       string
	SystemPrompt string
	Timeout      time.Duration
	// MaxTokens is max_output_tokens; 0 means DefaultOpenAIMaxTokens.
	MaxTokens int
	// ReasoningEffort is the run-wide reasoning.effort; "" sends none, so
	// the model's default applies. An agent's own setting overrides it.
	ReasoningEffort string
	HTTPClient      *http.Client
	OnStreamEvent   func(StreamEvent)
	// Stream asks for a streamed reply even without OnStreamEvent, as a
	// replay of a streamed run must.
	Stream bool
	// Replayer, when set, answers every call instead of the server.
	Replayer Replayer
	// Slots, when set, limits the calls in flight (SlotLimiter).
	Slots *SlotLimiter
}

// OpenAIBackend is the driver for the OpenAI Responses API
// (POST /v1/responses), the counterpart of AnthropicBackend.
//
// Why Responses, not Chat Completions: the reasoning models take
// reasoning.effort and max_output_tokens there, report cached, cache-write
// and reasoning tokens in one usage object, return reasoning summaries as
// their own items, and take store: false with nothing kept on the server;
// Chat Completions has no reasoning summary and is not where the reasoning
// models' features land first.
//
// A transcript maps as for Anthropic (wireTurns): the system prompt is the
// first input item, a developer message (not the top-level instructions,
// which newer models place after the input, uncached); then user and
// assistant messages, consecutive turns of one role joined. Every request
// sends store: false. The reply is the output_text of its message items;
// reasoning summaries (reasoning.summary "auto") are the call's reasoning,
// recorded and passed to OnStreamEvent, never parsed or sent back. Nothing
// of a reply but its text is sent back: with no function calls in the
// transcript, the API needs no reasoning item from an earlier turn, and a
// model that renders earlier reasoning (reasoning.context all_turns) simply
// has none. So nothing depends on server-side state.
//
// Caching is the API's own: a stable prefix is cached automatically (the
// task header and resume note layout keep it stable across a resume), and
// prompt_cache_key, from the model and system prompt, keeps a process's
// calls and its successors' on one key. The ledger records cached and
// cache-write tokens.
//
// temperature and top_p are never sent (reasoning models may refuse them),
// so a profile's are ignored. Retries: none here, as with Anthropic; the
// error says whether it is temporary.
type OpenAIBackend struct {
	baseURL       string
	model         string
	apiKey        string
	client        *http.Client
	system        string
	maxTokens     int
	effort        string
	onStreamEvent func(StreamEvent)
	stream        bool
	replayer      Replayer
	calls         *callRecorder
	prompts       promptEstimator
	slots         *SlotLimiter

	usageMu sync.Mutex
	usage   TokenUsage
}

// NewOpenAIBackend builds the driver, with the OpenAI API's base URL where
// config names none. It has no default model: a call without one fails.
func NewOpenAIBackend(config OpenAIConfig) *OpenAIBackend {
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
		maxTokens = DefaultOpenAIMaxTokens
	}
	return &OpenAIBackend{
		baseURL:       normalizeBaseURL(firstNonEmpty(config.BaseURL, defaultOpenAIBaseURL)),
		model:         strings.TrimSpace(config.Model),
		apiKey:        config.APIKey,
		system:        system,
		client:        client,
		maxTokens:     maxTokens,
		effort:        config.ReasoningEffort,
		onStreamEvent: config.OnStreamEvent,
		stream:        config.Stream || config.OnStreamEvent != nil,
		replayer:      config.Replayer,
		slots:         config.Slots,
	}
}

// SetCallLog makes the backend append a start and an outcome line to log
// for every call.
func (b *OpenAIBackend) SetCallLog(log *runlog.Log) {
	b.calls = &callRecorder{log: log, last: map[string]previousCall{}}
}

// Usage returns the token totals so far.
func (b *OpenAIBackend) Usage() TokenUsage {
	b.usageMu.Lock()
	defer b.usageMu.Unlock()
	return b.usage
}

func (b *OpenAIBackend) recordUsage(usage callUsage) {
	b.usageMu.Lock()
	defer b.usageMu.Unlock()
	b.usage.Requests++
	b.usage.PromptTokens += usage.prompt
	b.usage.CompletionTokens += usage.completion
	b.usage.CachedTokens += usage.cached
	b.usage.CacheCreationTokens += usage.cacheWrite
}

func (b *OpenAIBackend) Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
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

func (b *OpenAIBackend) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, target any) error {
	content, err := b.CompleteText(ctx, systemPrompt, userPrompt)
	if err != nil {
		return err
	}
	if err := json.Unmarshal([]byte(extractTrailingJSONObject(content)), target); err != nil {
		return ErrMalformedModelResponse
	}
	return nil
}

func (b *OpenAIBackend) CompleteText(ctx context.Context, systemPrompt, userPrompt string) (string, error) {
	return b.complete(ctx, []chatMessage{{Role: "system", Content: systemPrompt}, {Role: "user", Content: userPrompt}})
}

// CompleteMessages sends a whole chat transcript, mapped as the type's
// comment says.
func (b *OpenAIBackend) CompleteMessages(ctx context.Context, messages []runtime.Message) (string, error) {
	chat := make([]chatMessage, 0, len(messages))
	for _, message := range messages {
		chat = append(chat, chatMessage{Role: message.Role, Content: message.Content})
	}
	return b.complete(ctx, chat)
}

// openAIRequest is the Responses API request body.
type openAIRequest struct {
	Model           string                `json:"model"`
	Input           []openAIInputMessage  `json:"input"`
	MaxOutputTokens int                   `json:"max_output_tokens,omitempty"`
	Reasoning       *OpenAIReasoningParam `json:"reasoning,omitempty"`
	// Store is always sent, and false: nothing is kept on the server.
	Store          bool   `json:"store"`
	PromptCacheKey string `json:"prompt_cache_key,omitempty"`
	Stream         bool   `json:"stream,omitempty"`
}

// openAIInputMessage is an input message item, its content a plain string.
type openAIInputMessage struct {
	Type    string `json:"type"`
	Role    string `json:"role"`
	Content string `json:"content"`
}

// openAIRequestOf is the body for params and messages as the ledger holds
// them: a leading system message, then the turns.
func openAIRequestOf(params RequestParams, messages []chatMessage) openAIRequest {
	request := openAIRequest{
		Model:           params.Model,
		MaxOutputTokens: params.MaxTokens,
		Reasoning:       params.Reasoning,
		PromptCacheKey:  params.PromptCacheKey,
		Stream:          params.Stream,
		Input:           make([]openAIInputMessage, 0, len(messages)),
	}
	for _, message := range messages {
		role := message.Role
		if role == "system" {
			role = "developer"
		}
		request.Input = append(request.Input, openAIInputMessage{Type: "message", Role: role, Content: message.Content})
	}
	return request
}

// promptCacheKey keys the call's cache use by its model and system prompt,
// which a process, its successors after a resume and the other processes
// of one agent share.
func promptCacheKey(model string, wire []chatMessage) string {
	system := ""
	if len(wire) > 0 && wire[0].Role == "system" {
		system = wire[0].Content
	}
	digest := sha256.Sum256([]byte(model + "\n" + system))
	return "aos-" + hex.EncodeToString(digest[:8])
}

// effortFor is the reasoning.effort for the calling agent's setting: off is
// "none" ("low" on a model that refuses none), a budget the nearest effort
// (up to 2,048 tokens low, up to 16,384 medium, above that high), and no
// setting the run-wide effort, "" for the model's default.
func (b *OpenAIBackend) effortFor(info runtime.CallInfo) string {
	switch info.Reasoning {
	case runtime.ReasoningOff:
		// A router's id names the vendor first (openai/gpt-6.2-sol).
		if noEffortNone[b.model[strings.LastIndex(b.model, "/")+1:]] {
			return "low"
		}
		return "none"
	case runtime.ReasoningBudget:
		switch {
		case info.ReasoningBudgetTokens <= 2048:
			return "low"
		case info.ReasoningBudgetTokens <= 16384:
			return "medium"
		}
		return "high"
	}
	return b.effort
}

func (b *OpenAIBackend) complete(ctx context.Context, messages []chatMessage) (string, error) {
	if b.model == "" {
		return "", &OpenAIError{Status: "no model", Message: "the openai backend needs a model (AOS_LLM_MODEL or a profile's model)"}
	}
	if b.effort != "" && !ValidOpenAIEffort(b.effort) {
		return "", fmt.Errorf("%w: reasoning effort %q is none of %s", ErrUnsupportedReasoning, b.effort, strings.Join(openAIEfforts, ", "))
	}
	wire, err := wireTurns("openai", messages)
	if err != nil {
		return "", err
	}
	info, _ := runtime.CallInfoFrom(ctx)
	params := RequestParams{
		API:            APIOpenAIResponses,
		Model:          b.model,
		MaxTokens:      b.maxTokens,
		Stream:         b.stream,
		Reasoning:      &OpenAIReasoningParam{Effort: b.effortFor(info), Summary: "auto"},
		Store:          new(bool),
		PromptCacheKey: promptCacheKey(b.model, wire),
	}
	// What is left of the caller's token budget, less the prompt.
	if params.MaxTokens, err = b.prompts.replyCap(info, wire, params.MaxTokens); err != nil {
		return "", err
	}
	params.MaxTokens = max(params.MaxTokens, openAIMinOutputTokens)
	payload := openAIRequestOf(params, wire)
	admission, err := b.slots.Acquire(ctx)
	if err != nil {
		return "", err
	}
	pending := b.calls.start(ctx, b.baseURL, payload, params, wire, admission)
	started := time.Now()
	reply, err := b.send(ctx, payload)
	model := firstNonEmpty(reply.model, payload.Model)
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

// openAIReply is one call's result as the ledger records it.
type openAIReply struct {
	text, reasoning string
	model           string
	usage           callUsage
	counted         bool
	timing          replyTiming
	// stop is the response's status, or its incomplete reason, or
	// runtime.ReplyRepetition where the driver stopped the stream itself.
	stop string
}

type openAIUsage struct {
	InputTokens        int `json:"input_tokens"`
	InputTokensDetails struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens"`
	} `json:"input_tokens_details"`
	OutputTokens        int `json:"output_tokens"`
	OutputTokensDetails struct {
		ReasoningTokens *int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
	// Cost is what the call was charged, in dollars, where the server says
	// (OpenRouter's usage.cost); the OpenAI API sends none.
	Cost *float64 `json:"cost"`
}

// counts is the usage in the ledger's terms: input_tokens already includes
// the cached and cache-written tokens, and output_tokens the reasoning.
func (u openAIUsage) counts() callUsage {
	return callUsage{
		prompt:     u.InputTokens,
		completion: u.OutputTokens,
		cached:     u.InputTokensDetails.CachedTokens,
		cacheWrite: u.InputTokensDetails.CacheWriteTokens,
		reasoning:  u.OutputTokensDetails.ReasoningTokens,
		cost:       u.Cost,
	}
}

type openAIErrorBody struct {
	Type    string `json:"type"`
	Code    any    `json:"code"`
	Message string `json:"message"`
	Param   string `json:"param"`
}

type openAIResponse struct {
	Model  string `json:"model"`
	Status string `json:"status"`
	Output []struct {
		Type    string `json:"type"`
		Content []struct {
			Type    string `json:"type"`
			Text    string `json:"text"`
			Refusal string `json:"refusal"`
		} `json:"content"`
		// Summary is summary_text parts ({"text": ...}) on the OpenAI API;
		// OpenRouter has shown plain strings too, so each is read either way.
		Summary []json.RawMessage `json:"summary"`
	} `json:"output"`
	IncompleteDetails *struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *openAIErrorBody `json:"error"`
	// ErrorType is OpenRouter's class of a failed response
	// (context_length_exceeded, server, authentication, ...).
	ErrorType string       `json:"error_type"`
	Usage     *openAIUsage `json:"usage"`
}

// OpenAIError is an error reply from the Responses API, or a response that
// failed: its status, the error type, code and message it gave, and the
// request id and retry-after headers when sent. It holds nothing from the
// request.
type OpenAIError struct {
	StatusCode int
	Status     string
	Type       string
	Code       string
	Message    string
	RequestID  string
	RetryAfter string
	// Wait is RetryAfter read as a duration (or retry-after-ms), zero when
	// neither was sent or readable.
	Wait time.Duration
}

func (e *OpenAIError) Error() string {
	text := "openai request failed: " + e.Status
	for _, part := range []string{e.Type, e.Code, e.Message} {
		if part != "" {
			text += ": " + part
		}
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

// openAIBillingCodes are the 429s that waiting does not clear: credit or a
// spend limit has to change first.
var openAIBillingCodes = map[string]bool{
	"insufficient_quota":                true,
	"credit_balance_exhausted":          true,
	"organization_spend_limit_exceeded": true,
	"project_spend_limit_exceeded":      true,
	"api_key_spend_limit_exceeded":      true,
	"organization_usage_limit_exceeded": true,
}

// openAITemporaryCodes are the codes of a failed response, or of an error
// event in a stream, that may pass on a retry.
var openAITemporaryCodes = map[string]bool{
	"server_error":         true,
	"rate_limit_exceeded":  true,
	"slow_down":            true,
	"server_is_overloaded": true,
}

// Temporary reports whether the same request may succeed later: as
// temporaryFailure decides for an HTTP error, except a billing or quota
// 429, which a wait does not clear; and, for a response that failed or an
// error inside a stream (no status), only the codes that say so.
func (e *OpenAIError) Temporary() bool {
	if openAIBillingCodes[e.Code] || openAIBillingCodes[e.Type] {
		return false
	}
	if e.StatusCode == 0 {
		return openAITemporaryCodes[e.Code] && !e.OverContextWindow()
	}
	return temporaryFailure(e.StatusCode, e.Type, e.Message)
}

// RetryWait is the wait the server asked for.
func (e *OpenAIError) RetryWait() time.Duration { return e.Wait }

// HTTPStatus is the API's status (runtime.BackendStatus).
func (e *OpenAIError) HTTPStatus() int { return e.StatusCode }

// OverContextWindow reports whether the server refused the prompt as over
// the model's context window (runtime.ContextOverflow).
func (e *OpenAIError) OverContextWindow() bool {
	return overContextWindow(e.Type+" "+e.Code, e.Message)
}

// send makes the call's one request.
func (b *OpenAIBackend) send(ctx context.Context, payload openAIRequest) (openAIReply, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return openAIReply{}, err
	}
	if b.replayer != nil {
		recorded, err := b.replayer.Reply(ctx, body)
		if err != nil {
			return openAIReply{text: recorded.Content}, err
		}
		reply := openAIReply{text: recorded.Content, reasoning: recorded.Reasoning, counted: true,
			usage: callUsage{prompt: recorded.PromptTokens, completion: recorded.CompletionTokens, cached: recorded.CachedTokens,
				cacheWrite: recorded.CacheCreationTokens, reasoning: recorded.ReasoningTokens}}
		b.recordUsage(reply.usage)
		return reply, nil
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, b.baseURL+"/v1/responses", bytes.NewReader(body))
	if err != nil {
		return openAIReply{}, err
	}
	request.Header.Set("Content-Type", "application/json")
	if b.apiKey != "" {
		request.Header.Set("Authorization", "Bearer "+b.apiKey)
	}
	if payload.Stream {
		request.Header.Set("Accept", "text/event-stream")
	}
	response, err := b.client.Do(request)
	if err != nil {
		return openAIReply{}, err
	}
	defer response.Body.Close()
	if response.StatusCode >= 400 {
		return openAIReply{}, readOpenAIError(response)
	}
	var reply openAIReply
	var parsed openAIResponse
	if payload.Stream {
		reply, parsed, err = b.readStream(response.Body)
	} else if err = json.NewDecoder(response.Body).Decode(&parsed); err != nil {
		err = fmt.Errorf("%w: %v", ErrMalformedModelResponse, err)
	}
	reply.timing.headers(response.Header)
	if err != nil {
		// A stream cut short is not a completed request: its usage is not
		// counted.
		reply.usage, reply.counted = callUsage{}, false
		return reply, err
	}
	refused := responseText(&reply, parsed)
	if reply.counted {
		b.recordUsage(reply.usage)
	}
	if line, repeated := repeatedLine(reply.text); repeated {
		reply.stop = runtime.ReplyRepetition
		return reply, &runtime.UnusableReply{Reason: runtime.ReplyRepetition, Line: line}
	}
	return reply, responseError(parsed, reply.stop, refused)
}

// responseText fills reply from a complete response: the output_text of its
// messages, its reasoning summaries, its model, usage and stop. It returns
// a refusal's text, if the model refused.
func responseText(reply *openAIReply, parsed openAIResponse) string {
	var text, reasoning, refusals []string
	for _, item := range parsed.Output {
		switch item.Type {
		case "message":
			for _, part := range item.Content {
				switch part.Type {
				case "output_text":
					text = append(text, part.Text)
				case "refusal":
					refusals = append(refusals, part.Refusal)
				}
			}
		case "reasoning":
			for _, raw := range item.Summary {
				var part struct {
					Text string `json:"text"`
				}
				var text string
				if json.Unmarshal(raw, &text) != nil && json.Unmarshal(raw, &part) == nil {
					text = part.Text
				}
				if text != "" {
					reasoning = append(reasoning, text)
				}
			}
		}
	}
	reply.text, reply.reasoning = strings.Join(text, ""), strings.Join(reasoning, "\n")
	reply.model = firstNonEmpty(parsed.Model, reply.model)
	if parsed.Usage != nil {
		reply.usage, reply.counted = parsed.Usage.counts(), true
	}
	reply.stop = parsed.Status
	if parsed.IncompleteDetails != nil && parsed.IncompleteDetails.Reason != "" {
		reply.stop = parsed.IncompleteDetails.Reason
	}
	if len(refusals) > 0 {
		reply.stop = "refusal"
		return strings.Join(refusals, "\n")
	}
	return ""
}

// responseError is the error of a complete response that is not a usable
// reply: a refusal or a content filter (final), a reply cut at
// max_output_tokens (runtime.UnusableReply), a failed response (temporary
// as its code says), or any other incomplete one (final).
func responseError(parsed openAIResponse, stop, refused string) error {
	switch {
	case stop == "refusal":
		return &refusalError{text: fmt.Sprintf("%s: %s", ErrModelRefused, refused)}
	case stop == "content_filter":
		return &refusalError{text: ErrModelRefused.Error() + ": content_filter"}
	case parsed.Status == "failed":
		failure := &OpenAIError{Status: "response failed", Type: parsed.ErrorType}
		if parsed.Error != nil {
			failure.Type = firstNonEmpty(parsed.Error.Type, parsed.ErrorType)
			failure.Code, failure.Message = codeString(parsed.Error.Code), parsed.Error.Message
		}
		return failure
	}
	if err := unusableStop(stop); err != nil {
		return err
	}
	if parsed.Status == "incomplete" {
		return &OpenAIError{Status: "response incomplete", Code: stop}
	}
	return nil
}

func readOpenAIError(response *http.Response) error {
	failure := &OpenAIError{
		StatusCode: response.StatusCode,
		Status:     response.Status,
		RequestID:  response.Header.Get("x-request-id"),
		RetryAfter: response.Header.Get("retry-after"),
		Wait:       parseRetryAfter(response.Header, time.Now()),
	}
	raw, _ := io.ReadAll(io.LimitReader(response.Body, errorBodyLimit))
	var parsed struct {
		Error     *openAIErrorBody `json:"error"`
		ErrorType string           `json:"error_type"`
	}
	if json.Unmarshal(raw, &parsed) == nil {
		failure.Type = parsed.ErrorType
		if parsed.Error != nil {
			// OpenRouter's code is the HTTP status, a number; its class is
			// error_type, beside the error.
			failure.Type = firstNonEmpty(parsed.Error.Type, parsed.ErrorType)
			failure.Code, failure.Message = codeString(parsed.Error.Code), parsed.Error.Message
		}
	}
	return failure
}

// openAIStreamEvent is the union of the Responses API's server-sent
// events, as far as this driver reads them.
type openAIStreamEvent struct {
	Type     string           `json:"type"`
	Delta    string           `json:"delta"`
	Response *openAIResponse  `json:"response"`
	Code     any              `json:"code"`
	Message  string           `json:"message"`
	Error    *openAIErrorBody `json:"error"`
}

// readStream reads a streamed reply to its terminal event (completed,
// incomplete or failed), whose response object is the reply: text and
// reasoning summary deltas are only passed on as they come, and watched for
// a loop. It returns the reply as far as it got and the terminal response.
func (b *OpenAIBackend) readStream(body io.Reader) (openAIReply, openAIResponse, error) {
	var reply openAIReply
	var text strings.Builder
	var guard runtime.RepeatGuard
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, 64<<10), 8<<20)
	for scanner.Scan() {
		data, ok := strings.CutPrefix(scanner.Text(), "data: ")
		if !ok {
			continue
		}
		var event openAIStreamEvent
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			continue
		}
		switch event.Type {
		case "response.created", "response.in_progress":
			if event.Response != nil {
				reply.model = event.Response.Model
			}
		case "response.output_text.delta":
			reply.timing.token()
			b.emit(StreamEvent{Kind: StreamContent, Text: event.Delta})
			text.WriteString(event.Delta)
			if line, repeated := guard.Feed(event.Delta); repeated {
				// Stop reading: the caller closes the body, which ends the
				// request, so the loop costs no more tokens.
				reply.text, reply.stop = text.String(), runtime.ReplyRepetition
				b.emit(StreamEvent{Kind: StreamDone})
				return reply, openAIResponse{}, &runtime.UnusableReply{Reason: runtime.ReplyRepetition, Line: line}
			}
		case "response.reasoning_summary_text.delta":
			reply.timing.token()
			b.emit(StreamEvent{Kind: StreamThinking, Text: event.Delta})
		case "response.completed", "response.incomplete", "response.failed":
			b.emit(StreamEvent{Kind: StreamDone})
			if event.Response == nil {
				reply.text = text.String()
				return reply, openAIResponse{}, fmt.Errorf("%w: %s without its response", ErrMalformedModelResponse, event.Type)
			}
			return reply, *event.Response, nil
		case "error":
			failure := &OpenAIError{Status: "stream error", Code: codeString(event.Code), Message: event.Message}
			if event.Error != nil {
				failure.Type, failure.Code, failure.Message = event.Error.Type, firstNonEmpty(failure.Code, codeString(event.Error.Code)), firstNonEmpty(failure.Message, event.Error.Message)
			}
			reply.text = text.String()
			return reply, openAIResponse{}, failure
		}
	}
	reply.text = text.String()
	if err := scanner.Err(); err != nil {
		return reply, openAIResponse{}, err
	}
	return reply, openAIResponse{}, fmt.Errorf("%w: the stream ended before the response completed", ErrMalformedModelResponse)
}

// emit passes a stream event to OnStreamEvent, if set.
func (b *OpenAIBackend) emit(event StreamEvent) {
	if b.onStreamEvent != nil {
		b.onStreamEvent(event)
	}
}
