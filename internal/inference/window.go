package inference

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"time"
)

// RequireContextWindowEnv, set to a true value, has a run refuse to start
// when no context window is known (ResolveContextWindow found none).
const RequireContextWindowEnv = "AOS_REQUIRE_CONTEXT_WINDOW"

// Where a context window came from (ResolveContextWindow).
const (
	// WindowConfigured is a window the configuration set:
	// AOS_LLM_CONTEXT_WINDOW or a profile's context_window.
	WindowConfigured = "configured"
	// WindowUnknown is no window at all: the runtime falls back to
	// runtime.DefaultCompactionPolicy.
	WindowUnknown = "unknown"
)

// NoWindow says why the window is unknown.
const NoWindow = "no context window is known: AOS_LLM_CONTEXT_WINDOW is unset and the server reports none (neither /props nor /v1/models)"

// UnknownWindowWarning is what a run without a known context window says,
// on stderr and in its run record.
const UnknownWindowWarning = NoWindow + ", so compaction falls back to 24 messages or 8,000 characters, with no handoff. " +
	"Set AOS_LLM_CONTEXT_WINDOW, or " + RequireContextWindowEnv + "=1 to refuse to start without one"

// windowTimeout bounds each request for the window.
const windowTimeout = 5 * time.Second

// maxWindowBytes bounds each answer read.
const maxWindowBytes = 1 << 20

// Where a server reported its window (ResolveContextWindow).
const (
	WindowPropsSlot    = "props default_generation_settings.n_ctx"
	WindowProps        = "props n_ctx"
	WindowModelsMaxLen = "models max_model_len"
)

// ResolveContextWindow is config with its context window filled in when it
// has none and the server reports one, and where the window came from:
// WindowConfigured; a llama.cpp-style server's /props
// (default_generation_settings.n_ctx, the per-slot window, before n_ctx);
// a vLLM server's /v1/models max_model_len for config.Model, or for its
// only model when none is named or matches; or WindowUnknown. Only an
// OpenAI-compatible server is asked; the Anthropic API reports no window.
// A failed request is no answer.
func ResolveContextWindow(ctx context.Context, config BackendConfig, client *http.Client) (BackendConfig, string) {
	if config.ContextWindow > 0 {
		return config, WindowConfigured
	}
	if config.Kind == BackendAnthropic || config.Kind == BackendOpenAI || config.BaseURL == "" {
		return config, WindowUnknown
	}
	if client == nil {
		client = http.DefaultClient
	}
	root := strings.TrimSuffix(strings.TrimRight(config.BaseURL, "/"), "/v1")
	var props struct {
		Defaults struct {
			NCtx int `json:"n_ctx"`
		} `json:"default_generation_settings"`
		NCtx int `json:"n_ctx"`
	}
	if getWindowJSON(ctx, client, root+"/props", config.APIKey, &props) {
		switch {
		case props.Defaults.NCtx > 0:
			config.ContextWindow = props.Defaults.NCtx
			return config, WindowPropsSlot
		case props.NCtx > 0:
			config.ContextWindow = props.NCtx
			return config, WindowProps
		}
	}
	var models struct {
		Data []struct {
			ID          string `json:"id"`
			MaxModelLen int    `json:"max_model_len"`
		} `json:"data"`
	}
	if getWindowJSON(ctx, client, root+"/v1/models", config.APIKey, &models) {
		window := 0
		for _, model := range models.Data {
			if model.ID == config.Model {
				window = model.MaxModelLen
			}
		}
		if window == 0 && len(models.Data) == 1 {
			window = models.Data[0].MaxModelLen
		}
		if window > 0 {
			config.ContextWindow = window
			return config, WindowModelsMaxLen
		}
	}
	return config, WindowUnknown
}

// getWindowJSON reads url's JSON answer into v, with key as the bearer,
// and says whether it could.
func getWindowJSON(ctx context.Context, client *http.Client, url, key string, v any) bool {
	ctx, cancel := context.WithTimeout(ctx, windowTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return false
	}
	if key != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return false
	}
	return json.NewDecoder(io.LimitReader(resp.Body, maxWindowBytes)).Decode(v) == nil
}
