package inference_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/inference"
)

// dummyKey is no real key: it stands in for one in a temporary file.
const dummyKey = "dummy-test-key-0000"

func keyFile(t *testing.T, contents string, mode os.FileMode) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "model.key")
	if err := os.WriteFile(path, []byte(contents), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, mode); err != nil {
		t.Fatal(err)
	}
	return path
}

// clearKeys empties every variable a key or key file is read from.
func clearKeys(t *testing.T) {
	for _, name := range []string{"AOS_LLM_BACKEND", "AOS_LLM_API_KEY", "AOS_VLLM_API_KEY", inference.AnthropicKeyEnv,
		inference.LLMKeyFileEnv, inference.AnthropicKeyFileEnv, inference.OpenAIKeyEnv, inference.OpenAIKeyFileEnv} {
		t.Setenv(name, "")
	}
}

// A key file is read once, trimmed; one that its group or others can read,
// that is empty, holds more than a line or is not a file is refused. Every
// error names the path and none shows what the file holds.
func TestReadKeyFile(t *testing.T) {
	key, err := inference.ReadKeyFile(keyFile(t, "\n  "+dummyKey+" \r\n", 0o600))
	if err != nil || key != dummyKey {
		t.Fatalf("%q %v", key, err)
	}
	if key, err := inference.ReadKeyFile(keyFile(t, dummyKey, 0o400)); err != nil || key != dummyKey {
		t.Fatalf("owner read-only: %q %v", key, err)
	}
	for name, c := range map[string]struct {
		path string
		want string
	}{
		"world-readable": {keyFile(t, dummyKey, 0o604), "readable by its group or others (mode 0604)"},
		"group-readable": {keyFile(t, dummyKey, 0o640), "readable by its group or others (mode 0640)"},
		"empty":          {keyFile(t, " \n\t", 0o600), "empty"},
		"two lines":      {keyFile(t, dummyKey+"\n"+dummyKey+"\n", 0o600), "more than one line"},
		"directory":      {t.TempDir(), "not a regular file"},
		"missing":        {filepath.Join(t.TempDir(), "none.key"), "no such file or directory"},
	} {
		_, err := inference.ReadKeyFile(c.path)
		if !errors.Is(err, inference.ErrKeyFile) || !strings.Contains(err.Error(), c.path) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want the path and %q", name, err, c.want)
		}
		if err != nil && strings.Contains(err.Error(), dummyKey) {
			t.Errorf("%s: the error shows the key: %v", name, err)
		}
	}
}

// The key comes from --api-key-file or the kind's *_FILE variable; given
// with a second source, the call refuses rather than choose.
func TestApplyKeyFile(t *testing.T) {
	path := keyFile(t, dummyKey+"\n", 0o600)
	t.Run("flag", func(t *testing.T) {
		clearKeys(t)
		config, err := inference.LoadBackendConfigWithKeyFile(time.Minute, path)
		if err != nil || config.APIKey != dummyKey || config.KeySource != "file "+path {
			t.Fatalf("%v %v", config.KeySource, err)
		}
	})
	t.Run("variable", func(t *testing.T) {
		clearKeys(t)
		t.Setenv(inference.LLMKeyFileEnv, path)
		config, err := inference.LoadBackendConfigWithKeyFile(time.Minute, "")
		if err != nil || config.APIKey != dummyKey || config.KeySource != "file "+path {
			t.Fatalf("%v %v", config.KeySource, err)
		}
	})
	t.Run("anthropic", func(t *testing.T) {
		clearKeys(t)
		t.Setenv("AOS_LLM_BACKEND", "anthropic")
		t.Setenv(inference.AnthropicKeyFileEnv, path)
		// A local server's key is not the Anthropic key's other source.
		t.Setenv("AOS_LLM_API_KEY", "local")
		t.Setenv(inference.LLMKeyFileEnv, filepath.Join(t.TempDir(), "unused.key"))
		config, err := inference.LoadBackendConfigWithKeyFile(time.Minute, "")
		if err != nil || config.APIKey != dummyKey || config.Kind != inference.BackendAnthropic {
			t.Fatalf("%v %v", config.Kind, err)
		}
	})
	t.Run("openai", func(t *testing.T) {
		clearKeys(t)
		t.Setenv("AOS_LLM_BACKEND", "openai")
		t.Setenv(inference.OpenAIKeyFileEnv, path)
		// Neither a local server's key nor Anthropic's is the OpenAI key's
		// other source.
		t.Setenv("AOS_LLM_API_KEY", "local")
		t.Setenv(inference.AnthropicKeyEnv, "anthropic")
		t.Setenv(inference.LLMKeyFileEnv, filepath.Join(t.TempDir(), "unused.key"))
		config, err := inference.LoadBackendConfigWithKeyFile(time.Minute, "")
		if err != nil || config.APIKey != dummyKey || config.Kind != inference.BackendOpenAI || config.KeySource != "file "+path {
			t.Fatalf("%v %v", config.Kind, err)
		}
	})
	t.Run("none", func(t *testing.T) {
		clearKeys(t)
		t.Setenv("AOS_LLM_API_KEY", "from-env")
		config, err := inference.LoadBackendConfigWithKeyFile(time.Minute, "")
		if err != nil || config.APIKey != "from-env" || config.KeySource != "" {
			t.Fatalf("%v %v", config.KeySource, err)
		}
	})
	for name, c := range map[string]struct {
		env  map[string]string
		flag string
		want string
	}{
		"flag and variable":  {map[string]string{inference.LLMKeyFileEnv: path}, path, "both --api-key-file and " + inference.LLMKeyFileEnv + " are set"},
		"flag and value":     {map[string]string{"AOS_LLM_API_KEY": "v"}, path, "--api-key-file names a key file and AOS_LLM_API_KEY holds a key"},
		"variable and value": {map[string]string{inference.LLMKeyFileEnv: path, "AOS_VLLM_API_KEY": "v"}, "", inference.LLMKeyFileEnv + " names a key file and AOS_VLLM_API_KEY holds a key"},
		"anthropic file and value": {map[string]string{"AOS_LLM_BACKEND": "anthropic", inference.AnthropicKeyFileEnv: path, inference.AnthropicKeyEnv: "v"}, "",
			inference.AnthropicKeyFileEnv + " names a key file and " + inference.AnthropicKeyEnv + " holds a key"},
		"openai file and value": {map[string]string{"AOS_LLM_BACKEND": "openai", inference.OpenAIKeyFileEnv: path, inference.OpenAIKeyEnv: "v"}, "",
			inference.OpenAIKeyFileEnv + " names a key file and " + inference.OpenAIKeyEnv + " holds a key"},
	} {
		t.Run(name, func(t *testing.T) {
			clearKeys(t)
			for k, v := range c.env {
				t.Setenv(k, v)
			}
			config, err := inference.LoadBackendConfigWithKeyFile(time.Minute, c.flag)
			if !errors.Is(err, inference.ErrKeyFile) || !strings.Contains(err.Error(), c.want) || config.APIKey == dummyKey {
				t.Fatalf("%v, want %q", err, c.want)
			}
		})
	}
}
