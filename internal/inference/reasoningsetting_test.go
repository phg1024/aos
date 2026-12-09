package inference_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"aos/internal/inference"
	"aos/internal/runlog"
	"aos/internal/runtime"
)

// reasoningCall makes one chat-completions call with info on its context
// and returns the body sent and the call's start line.
func reasoningCall(t *testing.T, info runtime.CallInfo) ([]byte, inference.CallRecord) {
	t.Helper()
	var mu sync.Mutex
	var sent []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		sent = body
		mu.Unlock()
		json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": map[string]string{"content": "ok"}}}})
	}))
	defer srv.Close()
	backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: srv.URL, Model: "m", Timeout: time.Minute,
		Sampling: inference.Sampling{Temperature: 0.6, TopP: 0.95, MaxTokens: 512, ThinkingBudget: 2048}})
	path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
	log, err := runlog.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	backend.SetCallLog(log)
	if _, err := backend.CompleteText(runtime.WithCallInfo(context.Background(), info), "system", "user"); err != nil {
		t.Fatal(err)
	}
	records, err := runlog.Read[inference.CallRecord](path)
	if err != nil || len(records) == 0 || records[0].Phase != inference.PhaseStart {
		t.Fatalf("records = %+v, %v", records, err)
	}
	return sent, records[0]
}

// An agent's reasoning off sends chat_template_kwargs enable_thinking
// false and records it in the call's params; the run-wide thinking budget
// is still sent. Its budget mode sends its own reasoning_budget_tokens in
// place of the run-wide one. Without a setting the body is the one sent
// before: no chat_template_kwargs, every other byte the same. Each start
// line names the setting, and each body rebuilds byte for byte from the
// ledger.
func TestReasoningSettingsShapeTheBody(t *testing.T) {
	plain, plainStart := reasoningCall(t, runtime.CallInfo{PID: "pid-1"})
	if bytes.Contains(plain, []byte("chat_template_kwargs")) || plainStart.Params.ChatTemplateKwargs != nil {
		t.Fatalf("a call without a setting sent %s, params %+v", plain, plainStart.Params)
	}
	off, offStart := reasoningCall(t, runtime.CallInfo{PID: "pid-1", Reasoning: runtime.ReasoningOff})
	var body map[string]json.RawMessage
	if err := json.Unmarshal(off, &body); err != nil {
		t.Fatal(err)
	}
	if got := string(body["chat_template_kwargs"]); got != `{"enable_thinking":false}` {
		t.Fatalf("chat_template_kwargs = %s in %s", got, off)
	}
	if got := string(body["reasoning_budget_tokens"]); got != "2048" {
		t.Fatalf("the run-wide budget should still be sent: %s", off)
	}
	if got, ok := offStart.Params.ChatTemplateKwargs["enable_thinking"]; !ok || got != false {
		t.Fatalf("params = %+v", offStart.Params)
	}
	stripped := strings.Replace(string(off), `,"chat_template_kwargs":{"enable_thinking":false}`, "", 1)
	if stripped != string(plain) {
		t.Fatalf("the off body differs from the plain one by more than the switch:\n%s\n%s", off, plain)
	}
	if plainStart.ReasoningSetting != "" || offStart.ReasoningSetting != "off" {
		t.Fatalf("settings recorded: %q, %q", plainStart.ReasoningSetting, offStart.ReasoningSetting)
	}
	budget, budgetStart := reasoningCall(t, runtime.CallInfo{PID: "pid-1", Reasoning: runtime.ReasoningBudget, ReasoningBudgetTokens: 512})
	if want := strings.Replace(string(plain), `"reasoning_budget_tokens":2048`, `"reasoning_budget_tokens":512`, 1); string(budget) != want {
		t.Fatalf("the budget body differs from the plain one by more than its budget:\n%s\n%s", budget, plain)
	}
	if budgetStart.Params.ReasoningBudgetTokens != 512 || budgetStart.ReasoningSetting != "budget 512" {
		t.Fatalf("budget start = %+v", budgetStart)
	}
	for _, start := range []inference.CallRecord{plainStart, offStart, budgetStart} {
		rebuilt, err := inference.RebuildRequestBody(start.Params, start.Messages)
		digest := sha256.Sum256(rebuilt)
		if err != nil || hex.EncodeToString(digest[:]) != start.RequestSHA256 {
			t.Fatalf("rebuilt %s (err %v), recorded sha %s", rebuilt, err, start.RequestSHA256)
		}
	}
}

// The Anthropic Messages driver has no such switch: a call with a
// reasoning setting is refused before anything is sent.
func TestAnthropicRefusesAReasoningSetting(t *testing.T) {
	requests := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		json.NewEncoder(w).Encode(map[string]any{"model": "claude-sonnet-5-5", "content": []any{textBlock("ok")}, "stop_reason": "end_turn"})
	}))
	defer srv.Close()
	backend := inference.NewAnthropicBackend(inference.AnthropicConfig{BaseURL: srv.URL, Model: "claude-sonnet-5-5", MaxTokens: 4000})
	for _, info := range []runtime.CallInfo{{PID: "pid-1", Reasoning: runtime.ReasoningOff}, {PID: "pid-1", Reasoning: runtime.ReasoningBudget, ReasoningBudgetTokens: 512}} {
		if _, err := backend.CompleteText(runtime.WithCallInfo(context.Background(), info), "system", "user"); !errors.Is(err, inference.ErrUnsupportedReasoning) {
			t.Fatalf("%+v: err = %v", info, err)
		}
	}
	if requests != 0 {
		t.Fatalf("%d requests sent", requests)
	}
	if _, err := backend.CompleteText(runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: "pid-1"}), "system", "user"); err != nil || requests != 1 {
		t.Fatalf("a call without a setting: %v, %d requests", err, requests)
	}
}

// A call that is not its step's first names why on its start line (Ch 16
// smoke-2: a step made two calls and the ledger did not say why); the
// body sent is the same either way, so the request hash and replay are
// unchanged. A first call records no reason.
func TestACallRecordsWhyItIsNotItsStepsFirst(t *testing.T) {
	plain, first := reasoningCall(t, runtime.CallInfo{PID: "pid-1", Step: 3})
	if first.Reason != "" {
		t.Fatalf("a first call has reason %q", first.Reason)
	}
	for _, reason := range []string{runtime.CallRetry, runtime.CallResend} {
		body, start := reasoningCall(t, runtime.CallInfo{PID: "pid-1", Step: 3, Reason: reason})
		if start.Reason != reason || start.Repair || !bytes.Equal(body, plain) || start.RequestSHA256 != first.RequestSHA256 {
			t.Fatalf("%s: start %+v", reason, start)
		}
	}
	repair := runtime.AsRepair(runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: "pid-1", Step: 3}))
	info, _ := runtime.CallInfoFrom(repair)
	if _, start := reasoningCall(t, info); start.Reason != runtime.CallRepair || !start.Repair {
		t.Fatalf("repair: start %+v", start)
	}
}
