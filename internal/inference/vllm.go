package inference

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"aos/internal/kernel"
	"aos/internal/runtime"
)

var ErrMalformedModelResponse = errors.New("malformed model response")

type VLLMConfig struct {
	BaseURL       string
	Model         string
	APIKey        string
	SystemPrompt  string
	Timeout       time.Duration
	MaxRetries    int
	Sampling      Sampling
	HTTPClient    *http.Client
	OnStreamEvent func(StreamEvent)
	// Stream asks for a streamed reply even without OnStreamEvent, as a
	// replay of a streamed run must.
	Stream bool
	// Replayer, when set, answers every call instead of the server.
	Replayer Replayer
	// Slots, when set, limits the calls in flight (SlotLimiter).
	Slots *SlotLimiter
}

// Replayer answers a model call from a record instead of the network:
// aos replay's recorded replies. body is the exact request body.
type Replayer interface {
	Reply(ctx context.Context, body []byte) (RecordedReply, error)
}

// RecordedReply is a recorded call's raw reply and usage.
type RecordedReply struct {
	Content             string
	Reasoning           string
	PromptTokens        int
	CompletionTokens    int
	CachedTokens        int
	CacheCreationTokens int
	// ReasoningTokens is the recorded reasoning count, nil where the record
	// has none.
	ReasoningTokens *int
}

type VLLMBackend struct {
	baseURL       string
	model         string
	apiKey        string
	client        *http.Client
	system        string
	maxRetries    int
	onStreamEvent func(StreamEvent)
	sampling      Sampling
	stream        bool
	replayer      Replayer
	calls         *callRecorder
	prompts       promptEstimator
	slots         *SlotLimiter

	usageMu sync.Mutex
	usage   TokenUsage
}

// TokenUsage totals what the server reported across completed requests.
// PromptTokens includes CachedTokens and CacheCreationTokens.
type TokenUsage struct {
	Requests         int `json:"requests"`
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	CachedTokens     int `json:"cached_tokens"`
	// CacheCreationTokens are prompt tokens written to the cache, where the
	// server reports them (Anthropic).
	CacheCreationTokens int `json:"cache_creation_tokens,omitempty"`
}

// Usage returns the token totals so far.
func (b *VLLMBackend) Usage() TokenUsage {
	b.usageMu.Lock()
	defer b.usageMu.Unlock()
	return b.usage
}

func (b *VLLMBackend) recordUsage(usage *responseUsage) {
	b.usageMu.Lock()
	defer b.usageMu.Unlock()
	b.usage.Requests++
	if usage == nil {
		return
	}
	b.usage.PromptTokens += usage.PromptTokens
	b.usage.CompletionTokens += usage.CompletionTokens
	if usage.PromptTokensDetails != nil {
		b.usage.CachedTokens += usage.PromptTokensDetails.CachedTokens
	}
}

type StreamKind string

const (
	StreamThinking StreamKind = "thinking"
	StreamContent  StreamKind = "content"
	StreamDone     StreamKind = "done"
)

type StreamEvent struct {
	Kind StreamKind `json:"kind"`
	Text string     `json:"text,omitempty"`
}

// Sampling holds optional generation controls. Zero values leave the
// server default in place, except Temperature, which is always sent.
type Sampling struct {
	Temperature float64
	TopP        float64
	MaxTokens   int
	// ThinkingBudget caps reasoning tokens for servers that accept
	// reasoning_budget_tokens (llama.cpp-style servers such as Strata).
	ThinkingBudget int
}

type chatCompletionRequest struct {
	Model                 string        `json:"model"`
	Messages              []chatMessage `json:"messages"`
	Temperature           float64       `json:"temperature"`
	TopP                  float64       `json:"top_p,omitempty"`
	MaxTokens             int           `json:"max_tokens,omitempty"`
	ReasoningBudgetTokens int           `json:"reasoning_budget_tokens,omitempty"`
	// ChatTemplateKwargs go to the server's chat template: {"enable_thinking":
	// false} for an agent whose reasoning is off (runtime.ReasoningOff).
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
	Stream             bool           `json:"stream,omitempty"`
	StreamOptions      *streamOptions `json:"stream_options,omitempty"`
}

// templateKwargs are the chat_template_kwargs a call's reasoning setting
// sends, or nil for none.
func templateKwargs(reasoning string) map[string]any {
	if reasoning == runtime.ReasoningOff {
		return map[string]any{"enable_thinking": false}
	}
	return nil
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type responseUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	PromptTokensDetails *struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *completionDetails `json:"completion_tokens_details,omitempty"`
}

// completionDetails is the split of completion tokens an OpenAI-compatible
// server may send; ReasoningTokens is nil where it sends no count.
type completionDetails struct {
	ReasoningTokens *int `json:"reasoning_tokens,omitempty"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatCompletionResponse struct {
	Choices []struct {
		Message struct {
			Role             string `json:"role"`
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
		} `json:"message"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *responseUsage `json:"usage,omitempty"`
	// Timings is a llama.cpp server's compute timing for the reply.
	Timings *ServerTimings `json:"timings,omitempty"`
}

func NewVLLMBackend(config VLLMConfig) *VLLMBackend {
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
	return &VLLMBackend{
		baseURL:       strings.TrimRight(config.BaseURL, "/"),
		model:         config.Model,
		apiKey:        config.APIKey,
		system:        system,
		client:        client,
		maxRetries:    max(1, config.MaxRetries),
		onStreamEvent: config.OnStreamEvent,
		sampling:      config.Sampling,
		stream:        config.Stream || config.OnStreamEvent != nil,
		replayer:      config.Replayer,
		slots:         config.Slots,
	}
}

func (b *VLLMBackend) Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	content, err := b.complete(ctx, b.messages(request))
	if err != nil {
		return runtime.GenerateResult{}, err
	}
	content = extractTrailingJSONObject(content)
	result, err := normalizeGenerateResult(content)
	if err != nil {
		return runtime.GenerateResult{}, ErrMalformedModelResponse
	}
	return result, nil
}

func (b *VLLMBackend) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, target any) error {
	content, err := b.CompleteText(ctx, systemPrompt, userPrompt)
	if err != nil {
		return err
	}
	content = extractTrailingJSONObject(content)
	if err := json.Unmarshal([]byte(content), target); err != nil {
		return ErrMalformedModelResponse
	}
	return nil
}

// CompleteMessages sends a whole chat transcript unchanged.
func (b *VLLMBackend) CompleteMessages(ctx context.Context, messages []runtime.Message) (string, error) {
	chat := make([]chatMessage, 0, len(messages))
	for _, message := range messages {
		chat = append(chat, chatMessage{Role: message.Role, Content: message.Content})
	}
	return b.complete(ctx, chat)
}

func (b *VLLMBackend) CompleteText(ctx context.Context, systemPrompt, userPrompt string) (string, error) {
	messages := []chatMessage{
		{Role: "system", Content: systemPrompt},
		{Role: "user", Content: userPrompt},
	}
	return b.complete(ctx, messages)
}

type chatCompletionChunk struct {
	Choices []struct {
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
			Thinking         string `json:"thinking"`
		} `json:"delta"`
		FinishReason string `json:"finish_reason"`
	} `json:"choices"`
	Usage *responseUsage `json:"usage,omitempty"`
	// Timings is a llama.cpp server's compute timing, on the last chunk.
	Timings *ServerTimings `json:"timings,omitempty"`
}

func (b *VLLMBackend) complete(ctx context.Context, messages []chatMessage) (string, error) {
	payload := b.request(messages)
	info, _ := runtime.CallInfoFrom(ctx)
	payload.ChatTemplateKwargs = templateKwargs(info.Reasoning)
	if info.Reasoning == runtime.ReasoningBudget {
		// The agent's own budget replaces the run-wide one for its calls.
		payload.ReasoningBudgetTokens = info.ReasoningBudgetTokens
	}
	// What is left of the caller's token budget, less the prompt.
	limit, err := b.prompts.replyCap(info, payload.Messages, payload.MaxTokens)
	if err != nil {
		return "", err
	}
	payload.MaxTokens = limit
	admission, err := b.slots.Acquire(ctx)
	if err != nil {
		return "", err
	}
	pending := b.recordStart(ctx, payload, admission)
	started := time.Now()
	var usage *responseUsage
	reply, err := b.send(ctx, payload, &usage)
	// Released after the outcome line, and even if writing it panics.
	func() {
		defer b.slots.Release(pending.seq)
		b.recordOutcome(pending, payload.Model, usage, started, reply, err)
	}()
	if info.Meter != nil && usage != nil {
		info.Meter.Add(usage.PromptTokens + usage.CompletionTokens)
		if !info.Repair {
			info.Meter.SetPrompt(usage.PromptTokens)
		}
	}
	if err == nil && usage != nil {
		b.prompts.observe(info.PID, payload.Messages, usage.PromptTokens)
	}
	return reply.text, err
}

// chatReply is one call's reply: the text the parser reads, and the
// reasoning the server sent apart from it (reasoning_content, reasoning or
// thinking), which is recorded and never parsed.
type chatReply struct {
	text, reasoning string
	timing          replyTiming
	// stop is the finish_reason, or runtime.ReplyRepetition where the
	// driver stopped the stream itself.
	stop string
}

func (b *VLLMBackend) request(messages []chatMessage) chatCompletionRequest {
	payload := chatCompletionRequest{
		Model:                 b.model,
		Messages:              messages,
		Temperature:           b.sampling.Temperature,
		TopP:                  b.sampling.TopP,
		MaxTokens:             b.sampling.MaxTokens,
		ReasoningBudgetTokens: b.sampling.ThinkingBudget,
		Stream:                b.stream,
	}
	if payload.Stream {
		payload.StreamOptions = &streamOptions{IncludeUsage: true}
	}
	return payload
}

// send posts payload, retrying timeouts, and sets *usage from the reply.
func (b *VLLMBackend) send(ctx context.Context, payload chatCompletionRequest, usage **responseUsage) (reply chatReply, err error) {
	attempts := 0
	defer func() { reply.timing.attempts = attempts }()
	body, err := json.Marshal(payload)
	if err != nil {
		return chatReply{}, err
	}
	if b.replayer != nil {
		reply, err := b.replayer.Reply(ctx, body)
		if err != nil {
			return chatReply{text: reply.Content}, err
		}
		recorded := &responseUsage{PromptTokens: reply.PromptTokens, CompletionTokens: reply.CompletionTokens}
		if reply.ReasoningTokens != nil {
			recorded.CompletionTokensDetails = &completionDetails{ReasoningTokens: reply.ReasoningTokens}
		}
		if reply.CachedTokens > 0 {
			recorded.PromptTokensDetails = &struct {
				CachedTokens int `json:"cached_tokens"`
			}{reply.CachedTokens}
		}
		b.recordUsage(recorded)
		*usage = recorded
		return chatReply{text: reply.Content, reasoning: reply.Reasoning}, nil
	}
	var lastErr error
	for attempt := 0; attempt < b.maxRetries; attempt++ {
		attempts = attempt + 1
		httpRequest, err := http.NewRequestWithContext(ctx, http.MethodPost, b.baseURL+"/v1/chat/completions", bytes.NewReader(body))
		if err != nil {
			return chatReply{}, err
		}
		httpRequest.Header.Set("Content-Type", "application/json")
		if b.apiKey != "" {
			httpRequest.Header.Set("Authorization", "Bearer "+b.apiKey)
		}
		if b.stream {
			httpRequest.Header.Set("Accept", "text/event-stream")
		}

		response, err := b.client.Do(httpRequest)
		if err != nil {
			lastErr = err
			if isRetryableVLLMError(err) && attempt < b.maxRetries-1 {
				continue
			}
			return chatReply{}, err
		}

		if response.StatusCode >= 400 {
			// A ChatError says whether it is temporary; the runtime retries
			// only one that is (runtime.BackendError).
			lastErr = readChatError(response)
			response.Body.Close()
			var failure *ChatError
			if errors.As(lastErr, &failure) && failure.Temporary() && attempt < b.maxRetries-1 {
				continue
			}
			return chatReply{}, lastErr
		}

		var timing replyTiming
		timing.headers(response.Header)
		if b.stream {
			// Reasoning deltas are passed on and recorded apart from the
			// text, as a non-streamed reply's reasoning_content is: the
			// parser reads only the content.
			var fullResponse, reasoningText strings.Builder
			scanner := bufio.NewScanner(response.Body)
			var streamUsage *responseUsage
			var guard runtime.RepeatGuard
			stop := ""
			for scanner.Scan() {
				line := scanner.Text()
				if strings.HasPrefix(line, "data: ") {
					data := strings.TrimPrefix(line, "data: ")
					if data == "[DONE]" {
						break
					}
					var chunk chatCompletionChunk
					if err := json.Unmarshal([]byte(data), &chunk); err != nil {
						continue
					}
					if chunk.Usage != nil {
						streamUsage = chunk.Usage
					}
					if chunk.Timings != nil {
						timing.compute = chunk.Timings
					}
					if len(chunk.Choices) > 0 {
						if reason := chunk.Choices[0].FinishReason; reason != "" {
							stop = reason
						}
						delta := chunk.Choices[0].Delta
						for _, reasoning := range []string{delta.ReasoningContent, delta.Reasoning, delta.Thinking} {
							if reasoning != "" {
								timing.token()
								b.emit(StreamEvent{Kind: StreamThinking, Text: reasoning})
								reasoningText.WriteString(reasoning)
							}
						}
						if delta.Content != "" {
							timing.token()
							b.emit(StreamEvent{Kind: StreamContent, Text: delta.Content})
							fullResponse.WriteString(delta.Content)
							if line, repeated := guard.Feed(delta.Content); repeated {
								// Closing the body ends the request, so the
								// loop costs no more tokens; its usage never
								// came, so none is recorded.
								response.Body.Close()
								b.emit(StreamEvent{Kind: StreamDone})
								return chatReply{text: fullResponse.String(), reasoning: reasoningText.String(), timing: timing, stop: runtime.ReplyRepetition},
									&runtime.UnusableReply{Reason: runtime.ReplyRepetition, Line: line}
							}
						}
					}
				}
			}
			response.Body.Close()
			if err := scanner.Err(); err != nil {
				lastErr = err
				if isRetryableVLLMError(err) && attempt < b.maxRetries-1 {
					continue
				}
				return chatReply{text: fullResponse.String(), reasoning: reasoningText.String(), timing: timing}, err
			}
			b.recordUsage(streamUsage)
			*usage = streamUsage
			b.emit(StreamEvent{Kind: StreamDone})
			// A reply cut off at max_tokens is not repaired (runtime.UnusableReply).
			return chatReply{text: fullResponse.String(), reasoning: reasoningText.String(), timing: timing, stop: stop}, unusableStop(stop)
		}

		var parsed chatCompletionResponse
		err = json.NewDecoder(response.Body).Decode(&parsed)
		response.Body.Close()
		if err != nil {
			lastErr = err
			if attempt < b.maxRetries-1 {
				continue
			}
			return chatReply{}, err
		}
		if len(parsed.Choices) == 0 {
			lastErr = ErrMalformedModelResponse
			if attempt < b.maxRetries-1 {
				continue
			}
			return chatReply{}, ErrMalformedModelResponse
		}
		b.recordUsage(parsed.Usage)
		*usage = parsed.Usage
		message := parsed.Choices[0].Message
		timing.compute = parsed.Timings
		reply := chatReply{text: message.Content, reasoning: firstNonEmpty(message.ReasoningContent, message.Reasoning), timing: timing, stop: parsed.Choices[0].FinishReason}
		if line, repeated := repeatedLine(reply.text); repeated {
			reply.stop = runtime.ReplyRepetition
			return reply, &runtime.UnusableReply{Reason: runtime.ReplyRepetition, Line: line}
		}
		return reply, unusableStop(reply.stop)
	}
	if lastErr != nil {
		return chatReply{}, lastErr
	}
	return chatReply{}, ErrMalformedModelResponse
}

// emit passes a stream event to OnStreamEvent, if set.
func (b *VLLMBackend) emit(event StreamEvent) {
	if b.onStreamEvent != nil {
		b.onStreamEvent(event)
	}
}

func isRetryableVLLMError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return true
	}
	lower := strings.ToLower(err.Error())
	return strings.Contains(lower, "timeout") || strings.Contains(lower, "deadline exceeded")
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func (b *VLLMBackend) messages(request runtime.GenerateRequest) []chatMessage {
	return processMessages(b.system, request)
}

// processMessages is Generate's transcript: the backend's system prompt,
// the process line, then the history.
func processMessages(system string, request runtime.GenerateRequest) []chatMessage {
	messages := []chatMessage{
		{Role: "system", Content: system},
		{Role: "user", Content: fmt.Sprintf("Process role=%s pid=%s", request.Process.Role, request.Process.PID)},
	}
	for _, message := range request.History {
		messages = append(messages, chatMessage{
			Role:    message.Role,
			Content: message.Content,
		})
	}
	return messages
}

func extractTrailingJSONObject(input string) string {
	start := strings.LastIndex(input, "{")
	if start == -1 {
		return input
	}
	for candidateStart := start; candidateStart >= 0; candidateStart = previousBrace(input, candidateStart) {
		if candidateStart < 0 {
			break
		}
		candidate := strings.TrimSpace(input[candidateStart:])
		if json.Valid([]byte(candidate)) {
			return candidate
		}
	}
	return strings.TrimSpace(input)
}

func previousBrace(input string, before int) int {
	for i := before - 1; i >= 0; i-- {
		if input[i] == '{' {
			if utf8.ValidString(input[i:]) {
				return i
			}
			return i
		}
	}
	return -1
}

func normalizeGenerateResult(raw string) (runtime.GenerateResult, error) {
	var nested runtime.GenerateResult
	if err := json.Unmarshal([]byte(raw), &nested); err == nil && nested.Action.Type != "" {
		return nested, nil
	}

	var flat struct {
		Action    string `json:"action"`
		Reason    string `json:"reason"`
		Retryable bool   `json:"retryable"`
		Code      int    `json:"code"`
	}
	if err := json.Unmarshal([]byte(raw), &flat); err == nil && flat.Action != "" {
		code := flat.Code
		if code == 0 && flat.Action != "exit" {
			code = 0
		}
		status := runtimeExitStatus(flat.Action, code, flat.Reason, flat.Retryable)
		return runtime.GenerateResult{
			Action: runtime.GenerateAction{
				Type:       flat.Action,
				ExitStatus: &status,
			},
		}, nil
	}

	return runtime.GenerateResult{}, ErrMalformedModelResponse
}

func runtimeExitStatus(action string, code int, reason string, retryable bool) kernel.ExitStatus {
	if action != "exit" {
		return kernel.ExitStatus{
			Code:      code,
			Reason:    reason,
			Retryable: retryable,
		}
	}
	return kernel.ExitStatus{
		Code:      code,
		Reason:    reason,
		Retryable: retryable,
	}
}
