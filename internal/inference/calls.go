package inference

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"slices"
	"sync"
	"time"

	"aos/internal/runlog"
	"aos/internal/runtime"
)

// ChatMessage is one message of a chat request as sent and as recorded.
type ChatMessage = chatMessage

// RequestParams are a request's fields other than its messages, as sent:
// a field the request did not carry is not recorded.
type RequestParams struct {
	// API is the wire format: empty for chat completions, APIAnthropicMessages
	// for the Anthropic Messages API, APIOpenAIResponses for the OpenAI
	// Responses API. A record's body is rebuilt in it.
	API   string `json:"api,omitempty"`
	Model string `json:"model"`
	// Temperature is set on every chat-completions call, which always
	// sends it, and nil on an Anthropic call, which never does. Records
	// from before it was a pointer hold it either way.
	Temperature           *float64 `json:"temperature,omitempty"`
	TopP                  float64  `json:"top_p,omitempty"`
	MaxTokens             int      `json:"max_tokens,omitempty"`
	ReasoningBudgetTokens int      `json:"reasoning_budget_tokens,omitempty"`
	// ChatTemplateKwargs are sent where the calling agent's reasoning is off.
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
	Stream             bool           `json:"stream,omitempty"`
	StreamOptions      *streamOptions `json:"stream_options,omitempty"`
	// Thinking, CacheControl and Fallbacks are the Anthropic request's own
	// fields, recorded as sent.
	Thinking     *ThinkingParam     `json:"thinking,omitempty"`
	CacheControl *CacheControlParam `json:"cache_control,omitempty"`
	Fallbacks    string             `json:"fallbacks,omitempty"`
	// Tools and ToolChoice are a native-tools call's (native_tools): the
	// request turns its messages into tool calls and results from them.
	Tools      []AnthropicTool  `json:"tools,omitempty"`
	ToolChoice *ToolChoiceParam `json:"tool_choice,omitempty"`
	// ExplicitBreakpoints is whether the call put cache breakpoints on its
	// system prompt and its first turn (AnthropicConfig.ExplicitBreakpoints).
	ExplicitBreakpoints bool `json:"explicit_breakpoints,omitempty"`
	// Reasoning, Store and PromptCacheKey are the OpenAI Responses
	// request's own fields, recorded as sent (MaxTokens is its
	// max_output_tokens).
	Reasoning      *OpenAIReasoningParam `json:"reasoning,omitempty"`
	Store          *bool                 `json:"store,omitempty"`
	PromptCacheKey string                `json:"prompt_cache_key,omitempty"`
}

// The two lines of a call in the ledger.
const (
	// PhaseStart is written, and synced, before the request is sent: it
	// holds the request.
	PhaseStart = "start"
	// PhaseOutcome is written when the call returns: it holds the reply,
	// or the error, and the usage.
	PhaseOutcome = "outcome"
)

// CallRecord is one line of the calls ledger (runlog.CallsFile). A call
// has a start line and, once it returns, an outcome line naming the start;
// a start with no outcome was in flight when the process died. Ledgers
// from before the split have one line per finished call, with no phase,
// holding both halves.
//
// A start's messages are only those added since the same process's
// previous start (Base); one whose messages do not extend that one, such
// as after compaction, records them all with Base 0. RequestSHA256 is the
// hash of the exact request body, which RebuildRequestBody reproduces.
// Usage on outcomes makes running totals derivable after a kill.
type CallRecord struct {
	Seq   int    `json:"seq"`
	Phase string `json:"phase,omitempty"`
	// Start is the seq of an outcome's start line.
	Start   int       `json:"start,omitempty"`
	Time    time.Time `json:"time"`
	PID     string    `json:"pid,omitempty"`
	AgentID string    `json:"agent_id,omitempty"`
	Repair  bool      `json:"repair,omitempty"`
	// Reason says why a call is not its step's first: retry, resend or
	// repair (runtime.CallInfo.Reason); absent on a step's first call, and
	// on ledgers from before it was recorded (a repair there has Repair).
	Reason string `json:"reason,omitempty"`
	// Run is the kernel event that started the run (run.started).
	Run string `json:"run,omitempty"`
	// Step and ElapsedSeconds are the process's step and the seconds its
	// budget chain had used when the step began (runtime.CallInfo).
	Step           int     `json:"step,omitempty"`
	ElapsedSeconds float64 `json:"elapsed_s,omitempty"`
	// ReasoningSetting is, on a start line, the calling agent's reasoning
	// setting (runtime.CallInfo.ReasoningSetting): "off" or "budget N".
	// Absent, the agent had none and the call was sent with the run-wide
	// sampling. What was sent is in Params.
	ReasoningSetting string `json:"reasoning_setting,omitempty"`
	// QueuedMS is, on a start line, the time the call waited for a slot
	// of the backend's slot limiter (SlotsEnv) before it was sent; the
	// line's Time is when it was sent. QueuedBehind is the seq of the
	// call whose release let it in, absent when a slot was free. Both are
	// absent where no limiter was set.
	QueuedMS         *int64 `json:"queued_ms,omitempty"`
	QueuedBehind     int    `json:"queued_behind,omitempty"`
	Backend          string `json:"backend"`
	Model            string `json:"model"`
	PromptTokens     int    `json:"prompt_tokens"`
	CachedTokens     int    `json:"cached_tokens"`
	CompletionTokens int    `json:"completion_tokens"`
	// ReasoningTokens is the part of CompletionTokens the server counts as
	// reasoning (usage.completion_tokens_details.reasoning_tokens), where it
	// sends one; absent, nothing says how completion splits.
	ReasoningTokens *int `json:"reasoning_tokens,omitempty"`
	// CacheCreationTokens are prompt tokens written to the cache, where the
	// server reports them (Anthropic); they are part of PromptTokens.
	CacheCreationTokens int `json:"cache_creation_tokens,omitempty"`
	// CostUSD is what the server said the call was charged, in dollars,
	// where it says (OpenRouter's usage.cost); absent, the cost is the
	// tokens at the provider's prices.
	CostUSD   *float64 `json:"cost_usd,omitempty"`
	LatencyMS int64    `json:"latency_ms"`
	// FirstTokenMS is the time from sending to the first content or
	// thinking delta of a streamed reply, on the same clock as LatencyMS
	// (retried attempts included): queue and prefill before it, decode
	// after. It is absent on a call that was not streamed or got no token.
	FirstTokenMS *int64 `json:"first_token_ms,omitempty"`
	// ServerTiming holds the timing headers the server returned with a
	// reply (serverTimingHeaders), verbatim; most backends send none.
	ServerTiming map[string]string `json:"server_timing,omitempty"`
	// Timings is the server's own compute timing for the reply
	// (ServerTimings), recorded where the slot limiter is on and the
	// server sent one.
	Timings *ServerTimings `json:"timings,omitempty"`
	// Attempts is how many requests the backend sent for the call, where it
	// re-sent one inside the call (more than one), with a slot limiter. The
	// call held its slot through all of them, so a waiter's queued_ms
	// includes them; they are model service, not backoff: the re-send is
	// immediate.
	Attempts int    `json:"attempts,omitempty"`
	Error    string `json:"error,omitempty"`
	// ErrorStatus and ErrorType are a failed call's HTTP status and the
	// provider's error type ("refusal" for a refused reply), where the
	// server gave them. ErrorFinal says the driver called the failure not
	// temporary, so the step did not retry it, and RetryAfterSeconds is the
	// wait the server asked for. Outcomes from before drivers classified
	// errors have none of them, and a replay retries their errors as the
	// run did (RecordedCallError).
	ErrorStatus       int     `json:"error_status,omitempty"`
	ErrorType         string  `json:"error_type,omitempty"`
	ErrorFinal        bool    `json:"error_final,omitempty"`
	RetryAfterSeconds float64 `json:"retry_after_s,omitempty"`
	Response          string  `json:"response,omitempty"`
	// StopReason is why the reply ended, as the server said (stop_reason, or
	// finish_reason: end_turn, max_tokens, stop, length, refusal, ...), or
	// "repetition" where the driver stopped a stream that repeated a line or
	// a cycle of lines (runtime.ReplyRepetition). A reply cut off at the output limit or
	// stopped so is an unusable reply: its outcome also has the error, and
	// error_type "unusable_reply". Outcomes from before have none.
	StopReason string `json:"stop_reason,omitempty"`
	// Reasoning is the model's thinking where the server returns it apart
	// from the reply (Anthropic thinking blocks). It is never parsed.
	Reasoning string `json:"reasoning,omitempty"`
	// Params are on a start, or a one-line record from before the split; an
	// outcome carries none.
	Params        RequestParams `json:"params,omitzero"`
	Base          int           `json:"base,omitempty"`
	Messages      []ChatMessage `json:"messages,omitempty"`
	RequestSHA256 string        `json:"request_sha256"`
}

// Finished reports whether the record closes a call: an outcome, or a
// record from before calls had two lines.
func (c CallRecord) Finished() bool { return c.Phase != PhaseStart }

// HasRequest reports whether the record holds a request: a start, or a
// record from before calls had two lines.
func (c CallRecord) HasRequest() bool { return c.Phase != PhaseOutcome }

// InFlight returns the starts in records that no outcome names: calls in
// flight when the process died.
func InFlight(records []CallRecord) []CallRecord {
	closed := map[int]bool{}
	for _, record := range records {
		if record.Phase == PhaseOutcome {
			closed[record.Start] = true
		}
	}
	var open []CallRecord
	for _, record := range records {
		if record.Phase == PhaseStart && !closed[record.Seq] {
			open = append(open, record)
		}
	}
	return open
}

// RequestMessages rebuilds the full message list of the request that
// records[i] holds, following its base chain.
func RequestMessages(records []CallRecord, i int) []ChatMessage {
	bySeq := map[int]int{}
	for j, record := range records {
		bySeq[record.Seq] = j
	}
	var chain [][]ChatMessage
	for j, ok := i, true; ok; {
		chain = append(chain, records[j].Messages)
		if records[j].Base == 0 {
			break
		}
		j, ok = bySeq[records[j].Base]
	}
	var messages []ChatMessage
	for k := len(chain) - 1; k >= 0; k-- {
		messages = append(messages, chain[k]...)
	}
	return messages
}

// TemperatureSent is the temperature a chat-completions body carries: the
// recorded one, or 0, which that body sends when none is set.
func (p RequestParams) TemperatureSent() float64 {
	if p.Temperature == nil {
		return 0
	}
	return *p.Temperature
}

// RebuildRequestBody reproduces the exact body of a call from its params and
// its full message list (its base chain's messages plus its own), in the
// wire format params.API names.
func RebuildRequestBody(params RequestParams, messages []ChatMessage) ([]byte, error) {
	switch params.API {
	case APIAnthropicMessages:
		return json.Marshal(anthropicRequestOf(params, messages))
	case APIOpenAIResponses:
		return json.Marshal(openAIRequestOf(params, messages))
	}
	return json.Marshal(chatCompletionRequest{
		Model:                 params.Model,
		Messages:              messages,
		Temperature:           params.TemperatureSent(),
		TopP:                  params.TopP,
		MaxTokens:             params.MaxTokens,
		ReasoningBudgetTokens: params.ReasoningBudgetTokens,
		ChatTemplateKwargs:    params.ChatTemplateKwargs,
		Stream:                params.Stream,
		StreamOptions:         params.StreamOptions,
	})
}

// SetCallLog makes the backend append a start and an outcome line to log
// for every call.
func (b *VLLMBackend) SetCallLog(log *runlog.Log) {
	b.calls = &callRecorder{log: log, last: map[string]previousCall{}}
}

type callRecorder struct {
	log  *runlog.Log
	mu   sync.Mutex
	last map[string]previousCall
}

// previousCall is a process's last non-repair start, which the next one
// usually extends.
type previousCall struct {
	seq      int
	messages []chatMessage
}

// pendingCall is what recordStart wrote, for recordOutcome to close.
type pendingCall struct {
	seq  int
	sha  string
	info runtime.CallInfo
	// limited is whether a slot limiter admitted the call.
	limited bool
}

// requestHash is the hash of payload's exact body.
func requestHash(payload any) (string, error) {
	body, err := json.Marshal(payload)
	if err != nil {
		return "", err
	}
	digest := sha256.Sum256(body)
	return hex.EncodeToString(digest[:]), nil
}

func paramsOf(payload chatCompletionRequest) RequestParams {
	return RequestParams{Model: payload.Model, Temperature: &payload.Temperature, TopP: payload.TopP, MaxTokens: payload.MaxTokens, ReasoningBudgetTokens: payload.ReasoningBudgetTokens, ChatTemplateKwargs: payload.ChatTemplateKwargs, Stream: payload.Stream, StreamOptions: payload.StreamOptions}
}

// recordStart writes the call's start line before the request is sent.
func (b *VLLMBackend) recordStart(ctx context.Context, payload chatCompletionRequest, admission Admission) pendingCall {
	return b.calls.start(ctx, b.baseURL, payload, paramsOf(payload), payload.Messages, admission)
}

// recordOutcome writes the outcome line of the call pending started.
func (b *VLLMBackend) recordOutcome(pending pendingCall, model string, usage *responseUsage, started time.Time, reply chatReply, callErr error) {
	var counts callUsage
	if usage != nil {
		counts = callUsage{prompt: usage.PromptTokens, completion: usage.CompletionTokens}
		if usage.PromptTokensDetails != nil {
			counts.cached = usage.PromptTokensDetails.CachedTokens
		}
		if usage.CompletionTokensDetails != nil && usage.CompletionTokensDetails.ReasoningTokens != nil {
			reasoning := *usage.CompletionTokensDetails.ReasoningTokens
			counts.reasoning = &reasoning
		}
	}
	b.calls.outcome(pending, b.baseURL, model, counts, time.Since(started), reply.timing.since(started), reply.text, reply.reasoning, reply.stop, callErr)
}

// serverTimingHeaders are the response headers that carry a server's own
// timing, where a backend or a proxy in front of it sends one.
var serverTimingHeaders = []string{"Server-Timing", "Openai-Processing-Ms", "X-Envoy-Upstream-Service-Time"}

// replyTiming is what a reply showed of its own timing: when its first
// streamed token came, and the server's timing headers.
type replyTiming struct {
	firstToken time.Time
	server     map[string]string
	// compute is the server's timings object, where the reply had one.
	compute *ServerTimings
	// attempts is how many requests send made for the call.
	attempts int
}

// token notes the first streamed token.
func (t *replyTiming) token() {
	if t.firstToken.IsZero() {
		t.firstToken = time.Now()
	}
}

// headers keeps the server's timing headers.
func (t *replyTiming) headers(header http.Header) {
	for _, name := range serverTimingHeaders {
		if value := header.Get(name); value != "" {
			if t.server == nil {
				t.server = map[string]string{}
			}
			t.server[name] = value
		}
	}
}

// callTiming is a reply's timing as the ledger records it.
type callTiming struct {
	firstToken *int64
	server     map[string]string
	compute    *ServerTimings
	attempts   int
}

func (t replyTiming) since(started time.Time) callTiming {
	timing := callTiming{server: t.server, compute: t.compute, attempts: t.attempts}
	if !t.firstToken.IsZero() {
		ms := t.firstToken.Sub(started).Milliseconds()
		timing.firstToken = &ms
	}
	return timing
}

// callUsage is what the server reported for one call, in the ledger's
// terms: prompt includes cached and cacheWrite.
type callUsage struct {
	prompt, completion, cached, cacheWrite int
	// reasoning is the server's reasoning count, nil where it sent none.
	reasoning *int
	// cost is the server's charge in dollars, nil where it sent none.
	cost *float64
}

// start writes a call's start line: payload is the exact body, messages
// its message list as recorded (system first), admission how it got its
// slot. A nil recorder writes nothing.
func (recorder *callRecorder) start(ctx context.Context, backend string, payload any, params RequestParams, messages []chatMessage, admission Admission) pendingCall {
	info, _ := runtime.CallInfoFrom(ctx)
	pending := pendingCall{info: info, limited: admission.limited}
	if recorder == nil {
		return pending
	}
	sha, err := requestHash(payload)
	if err != nil {
		return pending
	}
	pending.sha = sha
	record := CallRecord{
		Phase:            PhaseStart,
		Time:             time.Now().UTC(),
		PID:              info.PID,
		AgentID:          info.AgentID,
		Repair:           info.Repair,
		Reason:           info.Reason,
		Run:              info.Run,
		Step:             info.Step,
		ElapsedSeconds:   info.Elapsed,
		ReasoningSetting: info.ReasoningSetting(),
		Backend:          backend,
		Model:            params.Model,
		Params:           params,
		Messages:         messages,
		RequestSHA256:    sha,
	}
	if admission.limited {
		queued := admission.Queued.Milliseconds()
		record.QueuedMS = &queued
		record.QueuedBehind = admission.Behind
	}
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	if previous, ok := recorder.last[info.PID]; ok && info.PID != "" && extends(messages, previous.messages) {
		record.Base = previous.seq
		record.Messages = messages[len(previous.messages):]
	}
	seq, err := recorder.log.Append(func(seq int) any {
		record.Seq = seq
		return record
	})
	if err != nil {
		return pending
	}
	pending.seq = seq
	if info.PID != "" && !info.Repair {
		recorder.last[info.PID] = previousCall{seq: seq, messages: slices.Clone(messages)}
	}
	return pending
}

// outcome writes the outcome line of the call pending started.
func (recorder *callRecorder) outcome(pending pendingCall, backend, model string, usage callUsage, latency time.Duration, timing callTiming, content, reasoning, stop string, callErr error) {
	if recorder == nil || pending.seq == 0 {
		return
	}
	info := pending.info
	record := CallRecord{
		Phase:               PhaseOutcome,
		Start:               pending.seq,
		Time:                time.Now().UTC(),
		PID:                 info.PID,
		AgentID:             info.AgentID,
		Repair:              info.Repair,
		Reason:              info.Reason,
		Run:                 info.Run,
		Step:                info.Step,
		Backend:             backend,
		Model:               model,
		PromptTokens:        usage.prompt,
		CompletionTokens:    usage.completion,
		ReasoningTokens:     usage.reasoning,
		CachedTokens:        usage.cached,
		CacheCreationTokens: usage.cacheWrite,
		CostUSD:             usage.cost,
		LatencyMS:           latency.Milliseconds(),
		FirstTokenMS:        timing.firstToken,
		ServerTiming:        timing.server,
		Response:            content,
		StopReason:          stop,
		Reasoning:           reasoning,
		RequestSHA256:       pending.sha,
	}
	if pending.limited {
		record.Timings = timing.compute
		if timing.attempts > 1 {
			record.Attempts = timing.attempts
		}
	}
	if callErr != nil {
		record.Error = callErr.Error()
		failure := failureOf(callErr)
		record.ErrorStatus, record.ErrorType, record.ErrorFinal = failure.status, failure.kind, failure.final
		record.RetryAfterSeconds = failure.retryAfter.Seconds()
	}
	_, _ = recorder.log.Append(func(seq int) any {
		record.Seq = seq
		return record
	})
}

func extends(messages, prefix []chatMessage) bool {
	return len(messages) >= len(prefix) && slices.Equal(messages[:len(prefix)], prefix)
}
