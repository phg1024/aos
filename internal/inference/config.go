package inference

import (
	"context"
	"os"
	"strconv"
	"strings"
	"time"

	"aos/internal/runlog"
	"aos/internal/runtime"
)

type BackendKind string

const (
	BackendVLLM             BackendKind = "vllm"
	BackendOllama           BackendKind = "ollama"
	BackendOpenAICompatible BackendKind = "openai-compatible"
	// BackendAnthropic speaks the Anthropic Messages API (AnthropicBackend).
	BackendAnthropic BackendKind = "anthropic"
	// BackendOpenAI speaks the OpenAI Responses API (OpenAIBackend). A
	// chat-completions server is BackendOpenAICompatible.
	BackendOpenAI BackendKind = "openai"
)

// AnthropicKeyEnv is where the anthropic kind reads its key when the
// environment selects it; a profile names its own in api_key_env.
const AnthropicKeyEnv = "ANTHROPIC_API_KEY"

// Backend is a model client as the runtime and agentflow use it: either
// wire format, with its usage totals and call ledger.
type Backend interface {
	Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error)
	CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, target any) error
	CompleteText(ctx context.Context, systemPrompt, userPrompt string) (string, error)
	CompleteMessages(ctx context.Context, messages []runtime.Message) (string, error)
	Usage() TokenUsage
	SetCallLog(log *runlog.Log)
}

type BackendConfig struct {
	Kind    BackendKind
	BaseURL string
	Model   string
	APIKey  string
	Timeout time.Duration
	// ContextWindow is the model context size in tokens; 0 means unknown.
	ContextWindow int
	// CompactRatio is the fraction of ContextWindow at which history is
	// compacted (AOS_COMPACT_RATIO, default 0.8).
	CompactRatio float64
	Sampling     Sampling
	// Slots is how many calls may be in flight at once (SlotsEnv); 0 means
	// no limiter.
	Slots int
	// NativeTools offers an agent's actions as native tools (native_tools;
	// AOS_LLM_NATIVE_TOOLS=1), for the Anthropic backend; off by default.
	NativeTools bool
	// ReasoningEffort is the openai backend's run-wide reasoning.effort
	// (AOS_LLM_REASONING_EFFORT, a profile's reasoning_effort); "" sends
	// none. Other kinds ignore it.
	ReasoningEffort string
	// KeyEnv is the variable APIKey was read from when AOS_LLM_API_KEY_ENV
	// named one (KeyEnvEnv); empty otherwise. It never holds the key.
	KeyEnv string
	// KeySource is where APIKey was read from when it was a key file
	// ("file <path>", ApplyKeyFile); empty for an environment value. It
	// never holds the key.
	KeySource string
}

type BackendOptions struct {
	SystemPrompt  string
	OnStreamEvent func(StreamEvent)
}

func LoadBackendConfig(defaultTimeout time.Duration) BackendConfig {
	kind := normalizeBackendKind(firstNonEmpty(
		os.Getenv("AOS_LLM_BACKEND"),
	))
	if kind == "" {
		kind = BackendVLLM
	}

	baseURL := normalizeBaseURL(firstNonEmpty(
		os.Getenv("AOS_LLM_BASE_URL"),
		os.Getenv("AOS_VLLM_BASE_URL"),
		defaultBaseURL(kind),
	))
	model := firstNonEmpty(
		os.Getenv("AOS_LLM_MODEL"),
		os.Getenv("AOS_VLLM_MODEL"),
		defaultModel(kind),
	)
	apiKey := firstNonEmpty(
		os.Getenv("AOS_LLM_API_KEY"),
		os.Getenv("AOS_VLLM_API_KEY"),
		defaultAPIKey(kind),
	)
	switch kind {
	case BackendAnthropic:
		// Only its own variable: an AOS_LLM_API_KEY meant for a local
		// server never goes to the Anthropic API.
		apiKey = strings.TrimSpace(os.Getenv(AnthropicKeyEnv))
	case BackendOpenAI:
		// Likewise for the OpenAI API.
		apiKey = strings.TrimSpace(os.Getenv(OpenAIKeyEnv))
	}
	keyEnv := strings.TrimSpace(os.Getenv(KeyEnvEnv))
	if keyEnv != "" {
		apiKey = strings.TrimSpace(os.Getenv(keyEnv))
	}

	return BackendConfig{
		Kind:            kind,
		BaseURL:         baseURL,
		Model:           model,
		APIKey:          apiKey,
		Timeout:         parseTimeoutEnv(defaultTimeout),
		ContextWindow:   parseContextWindowEnv(),
		CompactRatio:    parseCompactRatioEnv(),
		Slots:           parsePositiveIntEnv(SlotsEnv),
		NativeTools:     kind == BackendAnthropic && os.Getenv(NativeToolsEnv) == "1",
		ReasoningEffort: strings.ToLower(strings.TrimSpace(os.Getenv(ReasoningEffortEnv))),
		KeyEnv:          keyEnv,
		Sampling: Sampling{
			Temperature:    parseFloatEnv("AOS_LLM_TEMPERATURE"),
			TopP:           parseFloatEnv("AOS_LLM_TOP_P"),
			MaxTokens:      parsePositiveIntEnv("AOS_LLM_MAX_TOKENS"),
			ThinkingBudget: parsePositiveIntEnv("AOS_LLM_THINKING_BUDGET"),
		},
	}
}

// KeyEnvEnv names the variable the key is read from, in place of the
// kind's own (AOS_LLM_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY): for
// example OPENROUTER_API_KEY, for the openai backend pointed at OpenRouter.
// Only the variable's name is ever shown or recorded.
const KeyEnvEnv = "AOS_LLM_API_KEY_ENV"

// ReasoningEffortEnv sets the openai backend's run-wide reasoning.effort.
const ReasoningEffortEnv = "AOS_LLM_REASONING_EFFORT"

// NewBackendFromConfig builds the client config.Kind names: the Anthropic
// Messages driver for BackendAnthropic, the OpenAI Responses driver for
// BackendOpenAI, the chat-completions driver for every other kind.
func NewBackendFromConfig(config BackendConfig, options BackendOptions) Backend {
	if config.Kind == BackendOpenAI {
		return NewOpenAIBackend(OpenAIConfig{
			BaseURL:         config.BaseURL,
			Model:           config.Model,
			APIKey:          config.APIKey,
			SystemPrompt:    options.SystemPrompt,
			Timeout:         config.Timeout,
			OnStreamEvent:   options.OnStreamEvent,
			MaxTokens:       config.Sampling.MaxTokens,
			ReasoningEffort: config.ReasoningEffort,
			Slots:           NewSlotLimiter(config.Slots),
		})
	}
	if config.Kind == BackendAnthropic {
		return NewAnthropicBackend(AnthropicConfig{
			BaseURL:       config.BaseURL,
			Model:         config.Model,
			APIKey:        config.APIKey,
			SystemPrompt:  options.SystemPrompt,
			Timeout:       config.Timeout,
			OnStreamEvent: options.OnStreamEvent,
			MaxTokens:     config.Sampling.MaxTokens,
			Slots:         NewSlotLimiter(config.Slots),
			NativeTools:   config.NativeTools,
			// A new run always marks them; a replay follows its ledger.
			ExplicitBreakpoints: true,
		})
	}
	return NewVLLMBackend(VLLMConfig{
		BaseURL:       config.BaseURL,
		Model:         config.Model,
		APIKey:        config.APIKey,
		SystemPrompt:  options.SystemPrompt,
		Timeout:       config.Timeout,
		OnStreamEvent: options.OnStreamEvent,
		Sampling:      config.Sampling,
		Slots:         NewSlotLimiter(config.Slots),
	})
}

func (c BackendConfig) Label() string {
	if c.Model == "" {
		return string(c.Kind)
	}
	return string(c.Kind) + " / " + c.Model
}

func normalizeBackendKind(value string) BackendKind {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "vllm":
		return BackendVLLM
	case "ollama":
		return BackendOllama
	case "openai-compatible", "openai_compatible", "compatible":
		return BackendOpenAICompatible
	case "openai":
		return BackendOpenAI
	case "anthropic", "claude":
		return BackendAnthropic
	default:
		return BackendKind(strings.ToLower(strings.TrimSpace(value)))
	}
}

func defaultBaseURL(kind BackendKind) string {
	switch kind {
	case BackendOllama:
		return "http://localhost:11434"
	case BackendAnthropic:
		return defaultAnthropicBaseURL
	case BackendOpenAI:
		return defaultOpenAIBaseURL
	default:
		return "http://localhost:8001"
	}
}

func defaultModel(kind BackendKind) string {
	switch kind {
	case BackendOllama:
		return "qwen3.6:35b-a3b-mtp-q4_K_M"
	case BackendAnthropic:
		return defaultAnthropicModel
	case BackendOpenAI:
		// None: the OpenAI models differ in price by 80 times, so the
		// model is always named.
		return ""
	default:
		return "Qwen/Qwen3.5-27B"
	}
}

func defaultAPIKey(kind BackendKind) string {
	switch kind {
	case BackendOllama, BackendAnthropic, BackendOpenAI:
		return ""
	default:
		return "dummy"
	}
}

func normalizeBaseURL(value string) string {
	value = strings.TrimSpace(strings.TrimRight(value, "/"))
	if strings.HasSuffix(value, "/v1") {
		return strings.TrimSuffix(value, "/v1")
	}
	return value
}

func parseTimeoutEnv(fallback time.Duration) time.Duration {
	if seconds := firstNonEmpty(os.Getenv("AOS_LLM_TIMEOUT_SECONDS"), os.Getenv("AOS_VLLM_TIMEOUT_SECONDS")); seconds != "" {
		if parsed, err := time.ParseDuration(strings.TrimSpace(seconds) + "s"); err == nil && parsed > 0 {
			return parsed
		}
	}
	return fallback
}

func parseContextWindowEnv() int {
	return parsePositiveIntEnv("AOS_LLM_CONTEXT_WINDOW")
}

const defaultCompactRatio = 0.8

func parseCompactRatioEnv() float64 {
	ratio := parseFloatEnv("AOS_COMPACT_RATIO")
	if ratio <= 0 || ratio > 1 {
		return defaultCompactRatio
	}
	return ratio
}

// CompactionPolicy compacts at CompactRatio of a known context window and
// keeps the runtime defaults when the window is unknown.
func (c BackendConfig) CompactionPolicy() runtime.CompactionPolicy {
	if c.ContextWindow <= 0 {
		return runtime.CompactionPolicy{}
	}
	ratio := c.CompactRatio
	if ratio <= 0 || ratio > 1 {
		ratio = defaultCompactRatio
	}
	return runtime.ContextCompactionPolicy(c.ContextWindow, ratio)
}

// parsePositiveIntEnv returns 0 when the variable is unset or not a positive integer.
func parsePositiveIntEnv(name string) int {
	value, err := strconv.Atoi(strings.TrimSpace(os.Getenv(name)))
	if err != nil || value <= 0 {
		return 0
	}
	return value
}

// parseFloatEnv returns 0 when the variable is unset, invalid, or negative.
func parseFloatEnv(name string) float64 {
	value, err := strconv.ParseFloat(strings.TrimSpace(os.Getenv(name)), 64)
	if err != nil || value < 0 {
		return 0
	}
	return value
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		value = strings.TrimSpace(value)
		if value != "" {
			return value
		}
	}
	return ""
}
