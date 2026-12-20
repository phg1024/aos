package inference

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"time"
)

// Key files: a model API key read from a file rather than taken from an
// environment variable's value. The file's path may be shown; its contents
// never are, in an error, a log, a trace or a record.
const (
	// LLMKeyFileEnv names the key file of the chat-completions kinds (vllm,
	// ollama, openai-compatible), in place of AOS_LLM_API_KEY's value.
	LLMKeyFileEnv = "AOS_LLM_API_KEY_FILE"
	// AnthropicKeyFileEnv names the anthropic kind's key file, in place of
	// ANTHROPIC_API_KEY's value.
	AnthropicKeyFileEnv = "ANTHROPIC_API_KEY_FILE"
	// OpenAIKeyFileEnv names the openai kind's key file, in place of
	// OPENAI_API_KEY's value.
	OpenAIKeyFileEnv = "OPENAI_API_KEY_FILE"
)

// ErrKeyFile is a key file that cannot be used, or key sources that
// contradict each other.
var ErrKeyFile = errors.New("api key file")

// ReadKeyFile reads a model API key from path: a regular file that neither
// its group nor others may read, holding one non-empty line, trimmed of
// surrounding whitespace. Errors name the path and never the contents.
func ReadKeyFile(path string) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", fmt.Errorf("%w %s: %v", ErrKeyFile, path, cause(err))
	}
	if !info.Mode().IsRegular() {
		return "", fmt.Errorf("%w %s: not a regular file", ErrKeyFile, path)
	}
	if mode := info.Mode().Perm(); mode&0o044 != 0 {
		return "", fmt.Errorf("%w %s: readable by its group or others (mode %04o); make it private (chmod 600)", ErrKeyFile, path, mode)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("%w %s: %v", ErrKeyFile, path, cause(err))
	}
	key := strings.TrimSpace(string(raw))
	switch {
	case key == "":
		return "", fmt.Errorf("%w %s: empty", ErrKeyFile, path)
	case strings.ContainsAny(key, "\r\n"):
		return "", fmt.Errorf("%w %s: more than one line", ErrKeyFile, path)
	}
	return key, nil
}

// cause is a path error's reason without its path, which the caller names.
func cause(err error) error {
	if inner := errors.Unwrap(err); inner != nil {
		return inner
	}
	return err
}

// keyFileEnv is the key-file variable for kind.
func keyFileEnv(kind BackendKind) string {
	switch kind {
	case BackendAnthropic:
		return AnthropicKeyFileEnv
	case BackendOpenAI:
		return OpenAIKeyFileEnv
	}
	return LLMKeyFileEnv
}

// keyValueEnvs are the variables kind reads a key value from
// (LoadBackendConfig).
func keyValueEnvs(kind BackendKind) []string {
	switch kind {
	case BackendAnthropic:
		return []string{AnthropicKeyEnv}
	case BackendOpenAI:
		return []string{OpenAIKeyEnv}
	}
	return []string{"AOS_LLM_API_KEY", "AOS_VLLM_API_KEY"}
}

// LoadBackendConfigWithKeyFile is LoadBackendConfig with ApplyKeyFile:
// the environment's backend, its key read from keyFile (a command's
// --api-key-file, "" for none) or the kind's key-file variable. A key read
// from the variable AOS_LLM_API_KEY_ENV names is then removed from this
// process's environment, so a command it runs cannot inherit it under a
// name the sandbox does not know.
func LoadBackendConfigWithKeyFile(defaultTimeout time.Duration, keyFile string) (BackendConfig, error) {
	config, err := ApplyKeyFile(LoadBackendConfig(defaultTimeout), keyFile)
	if config.KeyEnv != "" {
		os.Unsetenv(config.KeyEnv)
	}
	return config, err
}

// ApplyKeyFile sets config's key from a key file: flagPath (a command's
// --api-key-file, "" when not given), else the kind's key-file variable
// (LLMKeyFileEnv, AnthropicKeyFileEnv or OpenAIKeyFileEnv). With neither, config is returned
// as it is. It refuses, rather than pick one, when both the flag and the
// variable name a file, or when a file is named and a key value is set too.
// KeySource on the result says where the key came from, by path only.
func ApplyKeyFile(config BackendConfig, flagPath string) (BackendConfig, error) {
	envName := keyFileEnv(config.Kind)
	envPath := strings.TrimSpace(os.Getenv(envName))
	flagPath = strings.TrimSpace(flagPath)
	path, source := flagPath, "--api-key-file"
	switch {
	case flagPath != "" && envPath != "":
		return config, fmt.Errorf("%w: both --api-key-file and %s are set; give one", ErrKeyFile, envName)
	case flagPath == "" && envPath == "":
		return config, nil
	case flagPath == "":
		path, source = envPath, envName
	}
	names := keyValueEnvs(config.Kind)
	if config.KeyEnv != "" {
		names = append(names, config.KeyEnv)
	}
	for _, name := range names {
		if strings.TrimSpace(os.Getenv(name)) != "" {
			return config, fmt.Errorf("%w: %s names a key file and %s holds a key; give one", ErrKeyFile, source, name)
		}
	}
	key, err := ReadKeyFile(path)
	if err != nil {
		return config, err
	}
	config.APIKey = key
	config.KeySource = "file " + path
	return config, nil
}
