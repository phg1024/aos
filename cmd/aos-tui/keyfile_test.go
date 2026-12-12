package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"aos/internal/inference"
)

// aos-tui refuses a key file its group or others can read before it makes
// anything, naming the path and never the key.
func TestStartupRefusesAnOpenKeyFile(t *testing.T) {
	const dummyKey = "dummy-test-key-0000"
	dir := t.TempDir()
	path := filepath.Join(dir, "open.key")
	if err := os.WriteFile(path, []byte(dummyKey), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o640); err != nil {
		t.Fatal(err)
	}
	stateDir := filepath.Join(dir, "state")
	var base []string
	for _, kv := range os.Environ() {
		if name, _, _ := strings.Cut(kv, "="); !strings.Contains(name, "API_KEY") {
			base = append(base, kv)
		}
	}
	cmd := exec.Command(os.Args[0], "-test.run=^TestStartupRefusesBeforeTheStateDirectory$")
	cmd.Env = append(base, "AOS_TUI_TEST_ARGS="+strings.Join([]string{"--api-key-file", path, "--state-dir", stateDir, "--workdir", dir}, "\n"))
	out, err := cmd.CombinedOutput()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 1 || !strings.Contains(string(out), path+": readable by its group or others (mode 0640)") {
		t.Fatalf("err %v, output:\n%s", err, out)
	}
	if strings.Contains(string(out), dummyKey) {
		t.Fatalf("the output shows the key:\n%s", out)
	}
	if _, statErr := os.Stat(stateDir); statErr == nil {
		t.Fatal("the refused start made its state directory")
	}
}

// The key-file variables leave the TUI's environment with the keys, so the
// commands it runs are not pointed at the file.
func TestKeyFileVariablesAreScrubbed(t *testing.T) {
	names := modelSet{}.keyVariables()
	for _, name := range []string{inference.LLMKeyFileEnv, inference.AnthropicKeyFileEnv} {
		if !slices.Contains(names, name) {
			t.Errorf("%s is not scrubbed: %v", name, names)
		}
	}
}
