package inference_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"aos/internal/inference"
)

// A server's /props gives the window when none is configured: the
// per-slot default_generation_settings.n_ctx first, then n_ctx. The
// request goes to the server's root, without /v1, with the key.
func TestResolveContextWindowReadsProps(t *testing.T) {
	for _, c := range []struct{ body, source string }{
		{`{"default_generation_settings":{"n_ctx":262144},"n_ctx":1048576}`, "props default_generation_settings.n_ctx"},
		{`{"n_ctx":32768}`, "props n_ctx"},
	} {
		var path, auth string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			path, auth = r.URL.Path, r.Header.Get("Authorization")
			_, _ = w.Write([]byte(c.body))
		}))
		config, source := inference.ResolveContextWindow(context.Background(),
			inference.BackendConfig{Kind: inference.BackendOpenAICompatible, BaseURL: server.URL + "/v1", APIKey: "k"}, server.Client())
		server.Close()
		want := map[string]int{"props default_generation_settings.n_ctx": 262144, "props n_ctx": 32768}[c.source]
		if source != c.source || config.ContextWindow != want || path != "/props" || auth != "Bearer k" {
			t.Fatalf("%s: source %q window %d path %q auth %q", c.body, source, config.ContextWindow, path, auth)
		}
		if policy := config.CompactionPolicy(); policy.MaxPromptTokens != int(float64(want)*0.8) || !policy.Handoff {
			t.Fatalf("%s: compaction %+v", c.body, policy)
		}
	}
}

// A configured window is kept and no server is asked; a server with no
// window, an error, or the Anthropic API leaves it unknown.
func TestResolveContextWindowUnknown(t *testing.T) {
	asked := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		asked++
		http.NotFound(w, r)
	}))
	defer server.Close()
	config, source := inference.ResolveContextWindow(context.Background(), inference.BackendConfig{Kind: inference.BackendOpenAICompatible, BaseURL: server.URL, ContextWindow: 8192}, server.Client())
	if source != inference.WindowConfigured || config.ContextWindow != 8192 || asked != 0 {
		t.Fatalf("configured: %q %d, asked %d", source, config.ContextWindow, asked)
	}
	for name, config := range map[string]inference.BackendConfig{
		"404":       {Kind: inference.BackendOpenAICompatible, BaseURL: server.URL},
		"anthropic": {Kind: inference.BackendAnthropic, BaseURL: server.URL},
		"no server": {Kind: inference.BackendOpenAICompatible, BaseURL: "http://127.0.0.1:1"},
	} {
		got, source := inference.ResolveContextWindow(context.Background(), config, server.Client())
		if source != inference.WindowUnknown || got.ContextWindow != 0 || got.CompactionPolicy() != (inference.BackendConfig{}).CompactionPolicy() {
			t.Fatalf("%s: %q %d", name, source, got.ContextWindow)
		}
	}
	if asked != 2 {
		t.Fatalf("asked %d times, want twice (the 404's /props and /v1/models)", asked)
	}
	empty := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte(`{"n_ctx":0}`)) }))
	defer empty.Close()
	if _, source := inference.ResolveContextWindow(context.Background(), inference.BackendConfig{BaseURL: empty.URL}, empty.Client()); source != inference.WindowUnknown {
		t.Fatalf("n_ctx 0: %q", source)
	}
}

// With no window in /props, a vLLM server's /v1/models gives the served
// model's max_model_len: the configured model's, else the only model's.
// Several models, none the configured one, leave the window unknown.
func TestResolveContextWindowReadsVLLMModels(t *testing.T) {
	for _, c := range []struct {
		name, model, body string
		want              int
	}{
		{"found", "qwen", `{"data":[{"id":"other","max_model_len":4096},{"id":"qwen","max_model_len":131072}]}`, 131072},
		{"the model not listed, one served", "qwen", `{"data":[{"id":"served","max_model_len":32768}]}`, 32768},
		{"several, none matching", "qwen", `{"data":[{"id":"a","max_model_len":4096},{"id":"b","max_model_len":8192}]}`, 0},
	} {
		var paths []string
		var auth string
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			paths, auth = append(paths, r.URL.Path), r.Header.Get("Authorization")
			if r.URL.Path != "/v1/models" {
				http.NotFound(w, r)
				return
			}
			_, _ = w.Write([]byte(c.body))
		}))
		config, source := inference.ResolveContextWindow(context.Background(),
			inference.BackendConfig{Kind: inference.BackendOpenAICompatible, BaseURL: server.URL + "/v1", Model: c.model, APIKey: "k"}, server.Client())
		server.Close()
		wantSource := inference.WindowModelsMaxLen
		if c.want == 0 {
			wantSource = inference.WindowUnknown
		}
		if config.ContextWindow != c.want || source != wantSource || len(paths) != 2 || paths[0] != "/props" || paths[1] != "/v1/models" || auth != "Bearer k" {
			t.Fatalf("%s: window %d source %q paths %v auth %q", c.name, config.ContextWindow, source, paths, auth)
		}
	}
}
