package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"aos/internal/inference"
	"aos/internal/runtime"
)

// Sampling left at zero is not sent, so the record says the server's
// default applies rather than showing a zero that was never used.
func TestBackendRecordShowsEffectiveSampling(t *testing.T) {
	record := backendRecord(inference.BackendConfig{Kind: inference.BackendOpenAICompatible, BaseURL: "http://phg-gpu.local:8080", Model: "m", APIKey: "secret", Timeout: 2 * time.Minute,
		Sampling: inference.Sampling{Temperature: 0.6, MaxTokens: 8192}})
	want := map[string]string{"temperature": "0.6", "top_p": "server default", "max_tokens": "8192", "thinking_budget": "server default", "context_window": "unknown", "timeout": "2m0s"}
	for name, value := range want {
		if record[name] != value {
			t.Errorf("%s = %q, want %q", name, record[name], value)
		}
	}
	for name, value := range record {
		if value == "secret" {
			t.Fatalf("the key is recorded as %s", name)
		}
	}
	if _, ok := record["api_key_source"]; ok {
		t.Errorf("an environment key has a source: %v", record)
	}
	if source := backendRecord(inference.BackendConfig{APIKey: "secret", KeySource: "file /k/model.key"})["api_key_source"]; source != "file /k/model.key" {
		t.Errorf("api_key_source = %q", source)
	}
	if set := backendRecord(inference.BackendConfig{ContextWindow: 262144, Sampling: inference.Sampling{TopP: 0.95, ThinkingBudget: 2048}}); set["top_p"] != "0.95" || set["thinking_budget"] != "2048" || set["context_window"] != "262144" {
		t.Errorf("set values = %v", set)
	}
}

// The run shows the client timeout it used, whatever became of the value. The value is seconds
// with an "s" added, so 2m is two milliseconds, and what cannot be parsed is the default.
func TestBackendRecordShowsTheTimeoutFromTheEnvironment(t *testing.T) {
	t.Setenv("AOS_VLLM_TIMEOUT_SECONDS", "")
	for value, want := range map[string]string{"1200": "20m0s", "": "2m0s", "2m": "2ms", "0": "2m0s", "soon": "2m0s"} {
		t.Setenv("AOS_LLM_TIMEOUT_SECONDS", value)
		if got := backendRecord(inference.LoadBackendConfig(120 * time.Second))["timeout"]; got != want {
			t.Errorf("AOS_LLM_TIMEOUT_SECONDS=%q recorded %s, want %s", value, got, want)
		}
	}
	t.Setenv("AOS_LLM_TIMEOUT_SECONDS", "1200")
	t.Setenv("AOS_VLLM_TIMEOUT_SECONDS", "30")
	if got := backendRecord(inference.LoadBackendConfig(120 * time.Second))["timeout"]; got != "20m0s" {
		t.Errorf("the older variable won: %s", got)
	}
}

// The slot limiter is in the run's record wherever it is set, for either
// driver, and absent where it is not, so a record without it ran with none.
func TestBackendRecordShowsTheSlotLimiter(t *testing.T) {
	for _, kind := range []inference.BackendKind{inference.BackendVLLM, inference.BackendAnthropic} {
		if got := backendRecord(inference.BackendConfig{Kind: kind, Slots: 1})["slots"]; got != "1" {
			t.Errorf("%s: slots %q", kind, got)
		}
		if _, ok := backendRecord(inference.BackendConfig{Kind: kind})["slots"]; ok {
			t.Errorf("%s: slots recorded without a limiter", kind)
		}
	}
}

// A run with no known context window says so on stderr and in its record,
// and keeps the fallback compaction; with --require-context-window it does
// not start. A window the server reports is used, and its source recorded.
func TestRunContextWindow(t *testing.T) {
	unknown := inference.BackendConfig{Kind: inference.BackendAnthropic}
	var stderr strings.Builder
	config, record, err := contextWindow(context.Background(), unknown, false, &stderr)
	if err != nil || config.ContextWindow != 0 || record["context_window_source"] != inference.WindowUnknown ||
		record["context_window_warning"] != inference.UnknownWindowWarning || !strings.Contains(stderr.String(), "WARNING: no context window is known") {
		t.Fatalf("unknown: %v %+v %q", err, record, stderr.String())
	}
	if config.CompactionPolicy() != (runtime.CompactionPolicy{}) {
		t.Fatalf("the fallback changed: %+v", config.CompactionPolicy())
	}
	stderr.Reset()
	if _, _, err := contextWindow(context.Background(), unknown, true, &stderr); err == nil || !strings.Contains(err.Error(), "refusing to start") || stderr.Len() != 0 {
		t.Fatalf("required: %v, stderr %q", err, stderr.String())
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"default_generation_settings":{"n_ctx":262144}}`))
	}))
	defer server.Close()
	config, record, err = contextWindow(context.Background(), inference.BackendConfig{Kind: inference.BackendOpenAICompatible, BaseURL: server.URL + "/v1"}, true, &stderr)
	if err != nil || config.ContextWindow != 262144 || record["context_window_source"] != "props default_generation_settings.n_ctx" || record["context_window_warning"] != "" || stderr.Len() != 0 {
		t.Fatalf("from props: %v %d %+v %q", err, config.ContextWindow, record, stderr.String())
	}
}
