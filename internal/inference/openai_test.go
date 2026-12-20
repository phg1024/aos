package inference_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"aos/internal/inference"
	"aos/internal/runlog"
	"aos/internal/runtime"
)

// responsesServer is an httptest server for /v1/responses: it records each
// request and answers with reply.
type responsesServer struct {
	server *httptest.Server

	mu       sync.Mutex
	bodies   []map[string]any
	raw      [][]byte
	headers  []http.Header
	reply    func(n int, w http.ResponseWriter)
	requests int
}

func newResponsesServer(t *testing.T, reply func(n int, w http.ResponseWriter)) *responsesServer {
	t.Helper()
	s := &responsesServer{reply: reply}
	s.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/v1/responses" {
			http.NotFound(w, r)
			return
		}
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		s.mu.Lock()
		s.requests++
		n := s.requests
		s.bodies, s.raw, s.headers = append(s.bodies, body), append(s.raw, raw), append(s.headers, r.Header.Clone())
		s.mu.Unlock()
		s.reply(n, w)
	}))
	t.Cleanup(s.server.Close)
	return s
}

// response is a Responses API reply body.
func response(status string, output []map[string]any, usage map[string]any) map[string]any {
	return map[string]any{"id": "resp_1", "object": "response", "model": "gpt-6.1-terra-2026-11-01", "status": status, "output": output, "usage": usage}
}

func responseReply(body map[string]any) func(int, http.ResponseWriter) {
	return func(_ int, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(body)
	}
}

func outputMessage(text string) map[string]any {
	return map[string]any{"type": "message", "role": "assistant", "status": "completed",
		"content": []map[string]any{{"type": "output_text", "text": text, "annotations": []any{}}}}
}

func reasoningItem(summary string) map[string]any {
	return map[string]any{"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque",
		"summary": []map[string]any{{"type": "summary_text", "text": summary}}}
}

func openAIUsage(input, cached, write, output, reasoning int) map[string]any {
	return map[string]any{"input_tokens": input, "output_tokens": output, "total_tokens": input + output,
		"input_tokens_details":  map[string]any{"cached_tokens": cached, "cache_write_tokens": write},
		"output_tokens_details": map[string]any{"reasoning_tokens": reasoning}}
}

func newOpenAI(t *testing.T, s *responsesServer, key string, mutate func(*inference.OpenAIConfig)) *inference.OpenAIBackend {
	t.Helper()
	config := inference.OpenAIConfig{BaseURL: s.server.URL + "/v1", Model: "gpt-6.1-terra", APIKey: key, Timeout: 5 * time.Second}
	if mutate != nil {
		mutate(&config)
	}
	return inference.NewOpenAIBackend(config)
}

func withCallLog(t *testing.T, backend inference.Backend) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
	log, err := runlog.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	backend.SetCallLog(log)
	return path
}

// A call is one POST /v1/responses with a bearer key: the system prompt as
// the first input item, a developer message, then the turns, consecutive
// ones of a role joined; store false, max_output_tokens, a reasoning
// summary asked for, a prompt_cache_key, and none of the chat-completions
// fields (max_tokens, temperature, top_p, chat_template_kwargs,
// reasoning_budget_tokens), which the API refuses. The reply is the
// output_text; the summary is the call's reasoning; usage goes to the
// ledger with cached, cache-write and reasoning tokens.
func TestOpenAIBackendSendsAResponsesRequest(t *testing.T) {
	key := testKey(t)
	s := newResponsesServer(t, responseReply(response("completed",
		[]map[string]any{reasoningItem("thought about it"), outputMessage("the reply")}, openAIUsage(1500, 1024, 200, 300, 120))))
	backend := newOpenAI(t, s, key, nil)
	path := withCallLog(t, backend)
	reply, err := backend.CompleteMessages(context.Background(), []runtime.Message{
		{Role: "system", Content: "You are AOS."}, {Role: "user", Content: "header"}, {Role: "notice", Content: "a note"},
		{Role: "assistant", Content: "done one"}, {Role: "tool", Content: "result"},
	})
	if err != nil || reply != "the reply" {
		t.Fatalf("reply %q, err %v", reply, err)
	}
	if got := s.headers[0].Get("Authorization"); got != "Bearer "+key {
		t.Fatal("the key should go as a bearer token")
	}
	body := s.bodies[0]
	input := inputOf(t, s.raw[0])
	wantInput := `[{"type":"message","role":"developer","content":"You are AOS."},{"type":"message","role":"user","content":"header\n\na note"},` +
		`{"type":"message","role":"assistant","content":"done one"},{"type":"message","role":"user","content":"result"}]`
	if input != wantInput {
		t.Fatalf("input %s\nwant  %s", input, wantInput)
	}
	reasoning, _ := json.Marshal(body["reasoning"])
	if body["model"] != "gpt-6.1-terra" || body["store"] != false || body["max_output_tokens"] != float64(inference.DefaultOpenAIMaxTokens) ||
		string(reasoning) != `{"summary":"auto"}` || !strings.HasPrefix(body["prompt_cache_key"].(string), "aos-") {
		t.Fatalf("body %s", s.raw[0])
	}
	for _, field := range []string{"max_tokens", "temperature", "top_p", "chat_template_kwargs", "reasoning_budget_tokens", "instructions", "messages"} {
		if _, ok := body[field]; ok {
			t.Fatalf("%s sent: %s", field, s.raw[0])
		}
	}
	records, _ := runlog.Read[inference.CallRecord](path)
	outcome := records[1]
	if outcome.PromptTokens != 1500 || outcome.CachedTokens != 1024 || outcome.CacheCreationTokens != 200 || outcome.CompletionTokens != 300 ||
		outcome.ReasoningTokens == nil || *outcome.ReasoningTokens != 120 || outcome.Reasoning != "thought about it" ||
		outcome.Model != "gpt-6.1-terra-2026-11-01" || outcome.StopReason != "completed" {
		t.Fatalf("outcome %+v", outcome)
	}
	if usage := backend.Usage(); usage.PromptTokens != 1500 || usage.CachedTokens != 1024 || usage.CacheCreationTokens != 200 || usage.CompletionTokens != 300 {
		t.Fatalf("usage %+v", usage)
	}
	raw, _ := os.ReadFile(path)
	if strings.Contains(string(raw), key) {
		t.Fatal("the key reached the ledger")
	}
}

// reasoning.effort: the run-wide one where the agent has no setting (none
// sent, the model's default, where neither); an agent's off is "none", or
// "low" on a model that refuses none; a budget maps to low, medium or high.
// A run-wide effort the API does not name is refused before any request.
func TestOpenAIBackendMapsTheReasoningSetting(t *testing.T) {
	s := newResponsesServer(t, responseReply(response("completed", []map[string]any{outputMessage("ok")}, openAIUsage(10, 0, 0, 2, 0))))
	effortOf := func(model, runWide string, ctx context.Context) any {
		t.Helper()
		backend := newOpenAI(t, s, "", func(c *inference.OpenAIConfig) { c.Model, c.ReasoningEffort = model, runWide })
		before := s.requests
		if _, err := backend.CompleteText(ctx, "s", "u"); err != nil {
			t.Fatal(err)
		}
		if s.requests != before+1 {
			t.Fatal("no request")
		}
		return s.bodies[len(s.bodies)-1]["reasoning"].(map[string]any)["effort"]
	}
	background := context.Background()
	for _, c := range []struct {
		model, runWide string
		ctx            context.Context
		want           any
	}{
		{"gpt-6.1-terra", "", background, nil},
		{"gpt-6.1-terra", "high", background, "high"},
		{"gpt-6.1-terra", "high", runtime.WithReasoning(background, runtime.ReasoningOff, 0), "none"},
		{"gpt-6.2-sol", "", runtime.WithReasoning(background, runtime.ReasoningOff, 0), "low"},
		{"gpt-6.1-terra", "", runtime.WithReasoning(background, runtime.ReasoningBudget, 1000), "low"},
		{"gpt-6.1-terra", "", runtime.WithReasoning(background, runtime.ReasoningBudget, 8000), "medium"},
		{"gpt-6.1-terra", "low", runtime.WithReasoning(background, runtime.ReasoningBudget, 32000), "high"},
	} {
		if got := effortOf(c.model, c.runWide, c.ctx); got != c.want {
			t.Errorf("%s, run-wide %q, %v: effort %v, want %v", c.model, c.runWide, c.ctx, got, c.want)
		}
	}
	backend := newOpenAI(t, s, "", func(c *inference.OpenAIConfig) { c.ReasoningEffort = "huge" })
	before := s.requests
	if _, err := backend.CompleteText(background, "s", "u"); !errors.Is(err, inference.ErrUnsupportedReasoning) || s.requests != before {
		t.Fatalf("an unknown effort: %v", err)
	}
}

// max_output_tokens is the profile's, or the default, lowered to what a
// token budget leaves, and never under the API's minimum of 16. With no
// model named, a call fails without a request.
func TestOpenAIBackendMaxOutputTokens(t *testing.T) {
	s := newResponsesServer(t, responseReply(response("completed", []map[string]any{outputMessage("ok")}, openAIUsage(10, 0, 0, 2, 0))))
	backend := newOpenAI(t, s, "", func(c *inference.OpenAIConfig) { c.MaxTokens = 1000 })
	if _, err := backend.CompleteText(context.Background(), "s", "u"); err != nil || s.bodies[0]["max_output_tokens"] != float64(1000) {
		t.Fatalf("configured: %v %v", s.bodies[0]["max_output_tokens"], err)
	}
	ctx := runtime.WithCallInfo(context.Background(), runtime.CallInfo{TokensLeft: 300})
	if _, err := backend.CompleteText(ctx, "s", "u"); err != nil || s.bodies[1]["max_output_tokens"].(float64) >= 300 {
		t.Fatalf("budget cap: %v %v", s.bodies[1]["max_output_tokens"], err)
	}
	ctx = runtime.WithCallInfo(context.Background(), runtime.CallInfo{MaxTokens: 5})
	if _, err := backend.CompleteText(ctx, "s", "u"); err != nil || s.bodies[2]["max_output_tokens"] != float64(16) {
		t.Fatalf("minimum: %v %v", s.bodies[2]["max_output_tokens"], err)
	}
	unnamed := newOpenAI(t, s, "", func(c *inference.OpenAIConfig) { c.Model = "" })
	if _, err := unnamed.CompleteText(context.Background(), "s", "u"); err == nil || !strings.Contains(err.Error(), "needs a model") || s.requests != 3 {
		t.Fatalf("no model: %v", err)
	}
}

func sseData(w http.ResponseWriter, events ...map[string]any) {
	w.Header().Set("Content-Type", "text/event-stream")
	for _, event := range events {
		data, _ := json.Marshal(event)
		w.Write([]byte("event: " + event["type"].(string) + "\ndata: " + string(data) + "\n\n"))
	}
}

// Streamed, reasoning summary deltas go to OnStreamEvent as thinking and
// text deltas as content; the terminal response is the reply, its usage
// counted.
func TestOpenAIBackendStreams(t *testing.T) {
	final := response("completed", []map[string]any{reasoningItem("plan"), outputMessage("hello world")}, openAIUsage(50, 0, 0, 9, 4))
	s := newResponsesServer(t, func(_ int, w http.ResponseWriter) {
		sseData(w,
			map[string]any{"type": "response.created", "response": map[string]any{"model": "gpt-6.1-terra-2026-11-01", "status": "in_progress"}},
			map[string]any{"type": "response.reasoning_summary_text.delta", "delta": "plan"},
			map[string]any{"type": "response.output_text.delta", "delta": "hello "},
			map[string]any{"type": "response.output_text.delta", "delta": "world"},
			map[string]any{"type": "response.completed", "response": final},
		)
	})
	var events []inference.StreamEvent
	backend := newOpenAI(t, s, "", func(c *inference.OpenAIConfig) {
		c.OnStreamEvent = func(event inference.StreamEvent) { events = append(events, event) }
	})
	path := withCallLog(t, backend)
	reply, err := backend.CompleteText(context.Background(), "s", "u")
	if err != nil || reply != "hello world" || s.bodies[0]["stream"] != true {
		t.Fatalf("reply %q, err %v", reply, err)
	}
	var kinds []string
	for _, event := range events {
		kinds = append(kinds, string(event.Kind)+":"+event.Text)
	}
	if got := strings.Join(kinds, ","); got != "thinking:plan,content:hello ,content:world,done:" {
		t.Fatalf("events %s", got)
	}
	records, _ := runlog.Read[inference.CallRecord](path)
	if records[1].PromptTokens != 50 || records[1].Reasoning != "plan" || records[1].FirstTokenMS == nil {
		t.Fatalf("outcome %+v", records[1])
	}

	// A stream that ends before its terminal event is not a reply, and its
	// usage is not counted; an error event carries its code.
	for _, c := range []struct {
		events    []map[string]any
		temporary bool
		want      string
	}{
		{[]map[string]any{{"type": "response.output_text.delta", "delta": "cut"}}, false, "ended before the response completed"},
		{[]map[string]any{{"type": "error", "code": "server_error", "message": "boom"}}, true, "server_error: boom"},
		{[]map[string]any{{"type": "error", "code": "invalid_prompt", "message": "no"}}, false, "invalid_prompt"},
	} {
		cut := newResponsesServer(t, func(_ int, w http.ResponseWriter) { sseData(w, c.events...) })
		backend := newOpenAI(t, cut, "", func(c *inference.OpenAIConfig) { c.Stream = true })
		_, err := backend.CompleteText(context.Background(), "s", "u")
		var classified runtime.BackendError
		temporary := errors.As(err, &classified) && classified.Temporary()
		if err == nil || !strings.Contains(err.Error(), c.want) || temporary != c.temporary || backend.Usage().Requests != 0 {
			t.Fatalf("%s: %v (temporary %t)", c.want, err, temporary)
		}
	}
}

// HTTP errors: the type and code the API gave, the request id and
// retry-after; temporary for a rate limit and an overload, not for a bad
// request, a bad key or a billing 429, which a wait does not clear; a
// prompt over the context window is read as such. The key appears in
// neither the error nor the ledger, which records the code.
func TestOpenAIBackendErrors(t *testing.T) {
	key := testKey(t)
	for _, c := range []struct {
		status            int
		kind, code        string
		message           string
		temporary, window bool
	}{
		{http.StatusBadRequest, "invalid_request_error", "context_length_exceeded", "Your input exceeds the context window of this model.", false, true},
		{http.StatusUnauthorized, "invalid_request_error", "invalid_api_key", "Incorrect API key provided.", false, false},
		{http.StatusTooManyRequests, "rate_limit_error", "rate_limit_exceeded", "Rate limit reached for requests", true, false},
		{http.StatusTooManyRequests, "insufficient_quota", "insufficient_quota", "You exceeded your current quota.", false, false},
		{http.StatusTooManyRequests, "rate_limit_error", "credit_balance_exhausted", "Credit balance exhausted.", false, false},
		{http.StatusServiceUnavailable, "service_unavailable_error", "server_is_overloaded", "Overloaded", true, false},
		{http.StatusInternalServerError, "server_error", "", "The server had an error.", true, false},
	} {
		s := newResponsesServer(t, func(_ int, w http.ResponseWriter) {
			w.Header().Set("x-request-id", "req_test")
			w.Header().Set("retry-after", "7")
			w.WriteHeader(c.status)
			json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"type": c.kind, "code": c.code, "message": c.message, "param": nil}})
		})
		backend := newOpenAI(t, s, key, nil)
		path := withCallLog(t, backend)
		_, err := backend.CompleteText(context.Background(), "system", "user")
		var failure *inference.OpenAIError
		if !errors.As(err, &failure) || failure.StatusCode != c.status || failure.Temporary() != c.temporary ||
			failure.OverContextWindow() != c.window || failure.RetryWait() != 7*time.Second {
			t.Fatalf("%d %s: err %v", c.status, c.code, err)
		}
		for _, want := range []string{c.kind, c.message, "request-id req_test", "retry-after 7"} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("%d: %q lacks %q", c.status, err, want)
			}
		}
		records, _ := runlog.Read[inference.CallRecord](path)
		raw, _ := os.ReadFile(path)
		outcome := records[1]
		if strings.Contains(err.Error(), key) || strings.Contains(string(raw), key) || outcome.ErrorStatus != c.status ||
			outcome.ErrorType != firstOf(c.code, c.kind) || outcome.ErrorFinal == c.temporary || s.requests != 1 {
			t.Fatalf("%d %s: ledger %+v", c.status, c.code, outcome)
		}
	}
}

func firstOf(values ...string) string {
	for _, value := range values {
		if value != "" {
			return value
		}
	}
	return ""
}

// A response that is not a usable reply: cut at max_output_tokens (an
// unusable reply, not repaired), stopped by the content filter or refused
// (final), failed with a server error (temporary); streamed or not.
func TestOpenAIBackendResponsesThatAreNoReply(t *testing.T) {
	refusal := map[string]any{"type": "message", "role": "assistant", "content": []map[string]any{{"type": "refusal", "refusal": "I can't help with that."}}}
	for _, c := range []struct {
		name  string
		body  map[string]any
		check func(error) bool
		stop  string
	}{
		{"max_output_tokens", func() map[string]any {
			r := response("incomplete", []map[string]any{outputMessage("{\"action\":")}, openAIUsage(10, 0, 0, 16, 0))
			r["incomplete_details"] = map[string]any{"reason": "max_output_tokens"}
			return r
		}(), func(err error) bool {
			var unusable *runtime.UnusableReply
			return errors.As(err, &unusable) && unusable.Reason == runtime.ReplyMaxTokens
		}, "max_output_tokens"},
		{"content_filter", func() map[string]any {
			r := response("incomplete", nil, openAIUsage(10, 0, 0, 0, 0))
			r["incomplete_details"] = map[string]any{"reason": "content_filter"}
			return r
		}(), func(err error) bool { return errors.Is(err, inference.ErrModelRefused) }, "content_filter"},
		{"refusal", response("completed", []map[string]any{refusal}, openAIUsage(10, 0, 0, 5, 0)),
			func(err error) bool {
				return errors.Is(err, inference.ErrModelRefused) && strings.Contains(err.Error(), "can't help")
			}, "refusal"},
		{"failed", func() map[string]any {
			r := response("failed", nil, nil)
			r["error"] = map[string]any{"code": "server_error", "message": "try again"}
			return r
		}(), func(err error) bool {
			var failure *inference.OpenAIError
			return errors.As(err, &failure) && failure.Temporary()
		}, "failed"},
	} {
		// Streamed, the same response ends the stream in its terminal
		// event: response.incomplete, response.completed or response.failed.
		for _, stream := range []bool{false, true} {
			reply := responseReply(c.body)
			if stream {
				reply = func(_ int, w http.ResponseWriter) {
					sseData(w, map[string]any{"type": "response." + c.body["status"].(string), "response": c.body})
				}
			}
			s := newResponsesServer(t, reply)
			backend := newOpenAI(t, s, "", func(config *inference.OpenAIConfig) { config.Stream = stream })
			path := withCallLog(t, backend)
			_, err := backend.CompleteText(context.Background(), "s", "u")
			records, _ := runlog.Read[inference.CallRecord](path)
			if !c.check(err) || records[1].StopReason != c.stop {
				t.Fatalf("%s stream=%v: %v, stop %q", c.name, stream, err, records[1].StopReason)
			}
		}
	}
}

// Every call's body is rebuilt from the ledger byte for byte, each call's
// turns recorded as a delta on the last, and a replay through the ledger
// gives the same replies and usage. Across steps the input only grows at
// its end, so the earlier call's input is a prefix of the later one's, and
// the prompt_cache_key holds: what caching needs. A process of another
// agent (another system prompt) gets another key.
func TestOpenAICallLedgerRebuildsEachRequest(t *testing.T) {
	s := newResponsesServer(t, responseReply(response("completed",
		[]map[string]any{reasoningItem("plan"), outputMessage("reply")}, openAIUsage(2000, 1536, 0, 30, 10))))
	backend := newOpenAI(t, s, testKey(t), func(c *inference.OpenAIConfig) { c.ReasoningEffort = "medium" })
	path := withCallLog(t, backend)
	ctx := runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: "pid-1"})
	history := []runtime.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "first"}}
	for range 3 {
		reply, err := backend.CompleteMessages(ctx, history)
		if err != nil {
			t.Fatal(err)
		}
		history = append(history, runtime.Message{Role: "assistant", Content: reply}, runtime.Message{Role: "user", Content: "more"})
	}
	records, _ := runlog.Read[inference.CallRecord](path)
	var starts []inference.CallRecord
	for i, record := range records {
		if record.Phase != inference.PhaseStart {
			continue
		}
		starts = append(starts, record)
		body, err := inference.RebuildRequestBody(record.Params, inference.RequestMessages(records, i))
		digest := sha256.Sum256(body)
		if err != nil || record.Params.API != inference.APIOpenAIResponses || hex.EncodeToString(digest[:]) != record.RequestSHA256 ||
			string(body) != string(s.raw[len(starts)-1]) {
			t.Fatalf("call %d: the rebuilt body differs:\n%s\n%s", len(starts), body, s.raw[len(starts)-1])
		}
	}
	if len(starts) != 3 || starts[1].Base != starts[0].Seq || starts[2].Base != starts[1].Seq {
		t.Fatalf("calls do not extend each other: %+v", starts)
	}
	for i := 1; i < len(s.raw); i++ {
		earlier, later := inputOf(t, s.raw[i-1]), inputOf(t, s.raw[i])
		if !strings.HasPrefix(later, strings.TrimSuffix(earlier, "]")) || s.bodies[i]["prompt_cache_key"] != s.bodies[0]["prompt_cache_key"] {
			t.Fatalf("call %d does not extend call %d's input under one key", i+1, i)
		}
	}
	other := newResponsesServer(t, responseReply(response("completed", []map[string]any{outputMessage("x")}, nil)))
	if _, err := newOpenAI(t, other, "", nil).CompleteText(context.Background(), "another agent", "u"); err != nil ||
		other.bodies[0]["prompt_cache_key"] == s.bodies[0]["prompt_cache_key"] {
		t.Fatalf("another system prompt shares the key: %v", err)
	}

	player := &ledgerPlayer{records: records}
	replayed := inference.NewOpenAIBackend(inference.OpenAIConfig{BaseURL: starts[0].Backend, Model: starts[0].Params.Model,
		MaxTokens: starts[0].Params.MaxTokens, ReasoningEffort: starts[0].Params.Reasoning.Effort, Replayer: player})
	history = []runtime.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "first"}}
	for range 3 {
		reply, err := replayed.CompleteMessages(ctx, history)
		if err != nil || reply != "reply" {
			t.Fatalf("replayed reply %q, err %v", reply, err)
		}
		history = append(history, runtime.Message{Role: "assistant", Content: reply}, runtime.Message{Role: "user", Content: "more"})
	}
	if got := replayed.Usage(); got != backend.Usage() {
		t.Fatalf("replayed usage %+v, recorded %+v", got, backend.Usage())
	}
}

// inputOf is the raw input array of a request body.
func inputOf(t *testing.T, raw []byte) string {
	t.Helper()
	var body struct {
		Input json.RawMessage `json:"input"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	return string(body.Input)
}

// AOS_LLM_BACKEND=openai selects the Responses driver, its key only from
// OPENAI_API_KEY, the OpenAI API's base URL, no default model, and the
// run-wide effort from AOS_LLM_REASONING_EFFORT; openai-compatible stays
// the chat-completions driver.
func TestLoadBackendConfigSelectsOpenAI(t *testing.T) {
	key := testKey(t)
	for _, name := range []string{"AOS_LLM_BASE_URL", "AOS_VLLM_BASE_URL", "AOS_LLM_MODEL", "AOS_VLLM_MODEL", "AOS_VLLM_API_KEY", inference.AnthropicKeyEnv} {
		t.Setenv(name, "")
	}
	t.Setenv("AOS_LLM_BACKEND", "openai")
	t.Setenv("AOS_LLM_API_KEY", "meant-for-a-local-server")
	t.Setenv(inference.OpenAIKeyEnv, key)
	t.Setenv(inference.ReasoningEffortEnv, "High")
	config := inference.LoadBackendConfig(time.Minute)
	if config.Kind != inference.BackendOpenAI || config.BaseURL != "https://api.openai.com" || config.Model != "" || config.APIKey != key || config.ReasoningEffort != "high" {
		t.Fatalf("config kind %q base %q model %q effort %q, key from OPENAI_API_KEY %t", config.Kind, config.BaseURL, config.Model, config.ReasoningEffort, config.APIKey == key)
	}
	if _, ok := inference.NewBackendFromConfig(config, inference.BackendOptions{}).(*inference.OpenAIBackend); !ok {
		t.Fatal("not the openai driver")
	}
	if profile := inference.EnvProfile("env", config); profile.APIKeyEnv != inference.OpenAIKeyEnv || profile.Sampling.ReasoningEffort != "high" {
		t.Fatalf("env profile %+v", profile)
	}
	t.Setenv(inference.OpenAIKeyEnv, "")
	if config := inference.LoadBackendConfig(time.Minute); config.APIKey != "" {
		t.Fatal("AOS_LLM_API_KEY was used for the OpenAI API")
	}
	t.Setenv("AOS_LLM_BACKEND", "openai-compatible")
	if config := inference.LoadBackendConfig(time.Minute); config.Kind != inference.BackendOpenAICompatible {
		t.Fatalf("openai-compatible is %q", config.Kind)
	} else if _, ok := inference.NewBackendFromConfig(config, inference.BackendOptions{}).(*inference.VLLMBackend); !ok {
		t.Fatal("openai-compatible should build the chat-completions driver")
	}
}

// An openai profile needs no base URL, reads its key from api_key_env, and
// carries its reasoning effort into the backend config.
func TestLoadProfilesGivesAnOpenAIProfileItsBaseURL(t *testing.T) {
	path := filepath.Join(t.TempDir(), "models.json")
	os.WriteFile(path, []byte(`{"profiles": [{"name": "gpt", "backend": "openai", "model": "gpt-6.1-terra", "api_key_env": "OPENAI_API_KEY",
		"sampling": {"reasoning_effort": "low", "max_tokens": 32000}}]}`), 0o644)
	profiles, err := inference.LoadProfiles(path)
	if err != nil || len(profiles) != 1 || profiles[0].BaseURL != "https://api.openai.com" || profiles[0].Backend != inference.BackendOpenAI {
		t.Fatalf("profiles %+v, %v", profiles, err)
	}
	config := profiles[0].Config("k", time.Minute)
	if config.ReasoningEffort != "low" || config.Sampling.MaxTokens != 32000 {
		t.Fatalf("config %+v", config)
	}
}

// Through OpenRouter's Responses endpoint, as its documentation shows it:
// summaries as plain strings, the charge in usage.cost (recorded as
// cost_usd), the HTTP status as a numeric error code beside error_type, a
// failed response classed by a top-level error_type, and a stream ended by
// data: [DONE]. The key comes from the variable AOS_LLM_API_KEY_ENV names.
func TestOpenAIBackendThroughOpenRouter(t *testing.T) {
	key := testKey(t)
	plain := response("completed", []map[string]any{
		{"type": "reasoning", "id": "rs_1", "summary": []any{"first thought", "second"}, "encrypted_content": "gAAAA"},
		outputMessage("ok"),
	}, openAIUsage(2048, 1024, 0, 20, 8))
	plain["model"] = "openai/gpt-6-luna"
	plain["usage"].(map[string]any)["cost"] = 0.000123
	s := newResponsesServer(t, responseReply(plain))
	backend := newOpenAI(t, s, key, func(c *inference.OpenAIConfig) { c.Model = "openai/gpt-6-luna" })
	path := withCallLog(t, backend)
	if reply, err := backend.CompleteText(context.Background(), "s", "u"); err != nil || reply != "ok" {
		t.Fatalf("%q %v", reply, err)
	}
	records, _ := runlog.Read[inference.CallRecord](path)
	if outcome := records[1]; outcome.Reasoning != "first thought\nsecond" || outcome.CostUSD == nil || *outcome.CostUSD != 0.000123 ||
		outcome.Model != "openai/gpt-6-luna" || outcome.CachedTokens != 1024 {
		t.Fatalf("outcome %+v", outcome)
	}

	for _, c := range []struct {
		status            int
		body              map[string]any
		temporary, window bool
	}{
		{http.StatusTooManyRequests, map[string]any{"error": map[string]any{"code": 429, "message": "Rate limit exceeded"}, "error_type": "rate_limit_exceeded"}, true, false},
		{http.StatusPaymentRequired, map[string]any{"error": map[string]any{"code": 402, "message": "Insufficient credits"}, "error_type": "payment_required"}, false, false},
		{529, map[string]any{"error": map[string]any{"code": 529, "message": "Provider overloaded"}}, true, false},
		{http.StatusBadRequest, map[string]any{"error": map[string]any{"code": 400, "message": "too long"}, "error_type": "context_length_exceeded"}, false, true},
	} {
		s := newResponsesServer(t, func(_ int, w http.ResponseWriter) {
			w.Header().Set("Retry-After", "3")
			w.WriteHeader(c.status)
			json.NewEncoder(w).Encode(c.body)
		})
		_, err := newOpenAI(t, s, key, nil).CompleteText(context.Background(), "s", "u")
		var failure *inference.OpenAIError
		if !errors.As(err, &failure) || failure.Temporary() != c.temporary || failure.OverContextWindow() != c.window ||
			failure.Code != strconv.Itoa(c.status) || strings.Contains(err.Error(), key) {
			t.Fatalf("%d: %v", c.status, err)
		}
	}

	failed := response("failed", nil, nil)
	failed["error"], failed["error_type"] = map[string]any{"code": "invalid_prompt", "message": "Input exceeds the context length"}, "context_length_exceeded"
	stream := newResponsesServer(t, func(_ int, w http.ResponseWriter) {
		sseData(w, map[string]any{"type": "response.failed", "response": failed})
		w.Write([]byte("data: [DONE]\n\n"))
	})
	_, err := newOpenAI(t, stream, key, func(c *inference.OpenAIConfig) { c.Stream = true }).CompleteText(context.Background(), "s", "u")
	var failure *inference.OpenAIError
	if !errors.As(err, &failure) || failure.Temporary() || !failure.OverContextWindow() || failure.Type != "context_length_exceeded" {
		t.Fatalf("failed response: %v", err)
	}
}

// AOS_LLM_API_KEY_ENV names the variable the key is read from, here
// OPENROUTER_API_KEY for the openai backend pointed at OpenRouter: the
// env profile names it, a key file beside it is refused, and once the
// command has read it, it is gone from the process environment.
func TestTheKeyVariableIsConfigurable(t *testing.T) {
	key := testKey(t)
	for _, name := range []string{"AOS_LLM_API_KEY", "AOS_VLLM_API_KEY", inference.OpenAIKeyEnv, inference.OpenAIKeyFileEnv, inference.LLMKeyFileEnv} {
		t.Setenv(name, "")
	}
	t.Setenv("AOS_LLM_BACKEND", "openai")
	t.Setenv("AOS_LLM_BASE_URL", "https://openrouter.ai/api/v1")
	t.Setenv(inference.KeyEnvEnv, "OPENROUTER_API_KEY")
	t.Setenv("OPENROUTER_API_KEY", key)
	config, err := inference.LoadBackendConfigWithKeyFile(time.Minute, "")
	if err != nil || config.APIKey != key || config.KeyEnv != "OPENROUTER_API_KEY" || config.BaseURL != "https://openrouter.ai/api" {
		t.Fatalf("config base %q key env %q, key read %t, %v", config.BaseURL, config.KeyEnv, config.APIKey == key, err)
	}
	if _, set := os.LookupEnv("OPENROUTER_API_KEY"); set {
		t.Fatal("the key's variable should be gone once read")
	}
	if profile := inference.EnvProfile("env", config); profile.APIKeyEnv != "OPENROUTER_API_KEY" {
		t.Fatalf("env profile reads %s", profile.APIKeyEnv)
	}
	t.Setenv("OPENROUTER_API_KEY", key)
	t.Setenv(inference.OpenAIKeyFileEnv, filepath.Join(t.TempDir(), "k"))
	if _, err := inference.LoadBackendConfigWithKeyFile(time.Minute, ""); !errors.Is(err, inference.ErrKeyFile) || !strings.Contains(err.Error(), "OPENROUTER_API_KEY holds a key") || strings.Contains(err.Error(), key) {
		t.Fatalf("a key file beside the named variable: %v", err)
	}
}

// A reply that repeats a cycle of three lines 25 times is stopped as
// unusable (runtime.ReplyRepetition), its ledger outcome saying
// "repetition". Streamed, the guard stops reading at the 20th cycle: the
// server here sends 25 and then holds the stream open, so a driver that
// read on would wait out its timeout. Responses sends usage only in its
// terminal event, so a stream stopped at a loop has none to count: the
// outcome records no tokens, where the Messages driver has the input count
// from message_start. Not streamed, the whole reply is checked and its
// usage counted.
func TestOpenAIStopsAReplyRepeatingACycleOfLines(t *testing.T) {
	const cycle = "Checking the file again.\nThe file is unchanged.\nI will check it once more.\n"
	const line = "Checking the file again. / The file is unchanged. / I will check it once more."
	lead := "I need to confirm the output first.\n"
	for _, stream := range []bool{true, false} {
		release := make(chan struct{})
		s := newResponsesServer(t, func(_ int, w http.ResponseWriter) {
			if !stream {
				responseReply(response("completed", []map[string]any{outputMessage(lead + strings.Repeat(cycle, 25))},
					openAIUsage(300, 200, 0, 900, 50)))(0, w)
				return
			}
			events := []map[string]any{
				{"type": "response.created", "response": map[string]any{"model": "gpt-6.1-terra-2026-11-01", "status": "in_progress", "usage": nil}},
				{"type": "response.output_text.delta", "delta": lead},
			}
			for range 25 {
				events = append(events, map[string]any{"type": "response.output_text.delta", "delta": cycle})
			}
			sseData(w, events...)
			w.(http.Flusher).Flush()
			select {
			case <-release:
			case <-time.After(10 * time.Second):
			}
		})
		backend := newOpenAI(t, s, "", func(c *inference.OpenAIConfig) { c.Stream = stream })
		path := withCallLog(t, backend)
		reply, err := backend.CompleteText(context.Background(), "s", "u")
		close(release)
		var unusable *runtime.UnusableReply
		if !errors.As(err, &unusable) || unusable.Reason != runtime.ReplyRepetition || unusable.Line != line {
			t.Fatalf("stream=%v: err %v", stream, err)
		}
		records, _ := runlog.Read[inference.CallRecord](path)
		outcome := records[1]
		if outcome.StopReason != runtime.ReplyRepetition {
			t.Fatalf("stream=%v: stop %q", stream, outcome.StopReason)
		}
		usage := backend.Usage()
		if stream {
			if n := strings.Count(reply, "The file is unchanged."); n != runtime.ReplyRepeatLimit {
				t.Fatalf("read %d cycles, want the stream stopped at %d", n, runtime.ReplyRepeatLimit)
			}
			if outcome.PromptTokens != 0 || outcome.CompletionTokens != 0 || usage.PromptTokens != 0 {
				t.Fatalf("a stopped stream has no usage to count: outcome %+v, usage %+v", outcome, usage)
			}
			continue
		}
		if outcome.PromptTokens != 300 || outcome.CachedTokens != 200 || outcome.CompletionTokens != 900 ||
			usage.PromptTokens != 300 || usage.CompletionTokens != 900 || usage.Requests != 1 {
			t.Fatalf("whole reply: usage not counted: outcome %+v, usage %+v", outcome, usage)
		}
	}
}
