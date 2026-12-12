package main

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// aos run refuses a key file it cannot use, or a key given twice, before
// any model call, naming the path and never the key.
func TestRunRefusesAnUnusableKeyFile(t *testing.T) {
	if args := os.Getenv("AOS_RUN_TEST_ARGS"); args != "" {
		run(strings.Split(args, "\n"))
		return
	}
	const dummyKey = "dummy-test-key-0000"
	dir := t.TempDir()
	open := filepath.Join(dir, "open.key")
	private := filepath.Join(dir, "private.key")
	for path, mode := range map[string]os.FileMode{open: 0o644, private: 0o600} {
		if err := os.WriteFile(path, []byte(dummyKey+"\n"), mode); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(path, mode); err != nil {
			t.Fatal(err)
		}
	}
	var base []string
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		if !strings.Contains(name, "API_KEY") && name != "AOS_LLM_BACKEND" {
			base = append(base, kv)
		}
	}
	for name, c := range map[string]struct {
		env  []string
		args []string
		want string
	}{
		"group or world readable": {nil, []string{"--api-key-file", open}, open + ": readable by its group or others (mode 0644)"},
		"flag and variable":       {[]string{"AOS_LLM_API_KEY_FILE=" + private}, []string{"--api-key-file", private}, "both --api-key-file and AOS_LLM_API_KEY_FILE are set"},
		"file and value":          {[]string{"AOS_LLM_API_KEY_FILE=" + private, "AOS_LLM_API_KEY=v"}, nil, "AOS_LLM_API_KEY_FILE names a key file and AOS_LLM_API_KEY holds a key"},
	} {
		args := append(c.args, "--workflow", filepath.Join(dir, "absent.json"), "goal")
		cmd := exec.Command(os.Args[0], "-test.run=^TestRunRefusesAnUnusableKeyFile$", "-test.count=1")
		cmd.Env = append(append(append([]string{}, base...), c.env...), "AOS_RUN_TEST_ARGS="+strings.Join(args, "\n"))
		out, err := cmd.CombinedOutput()
		var exit *exec.ExitError
		if !errors.As(err, &exit) || exit.ExitCode() != 1 || !strings.Contains(string(out), c.want) {
			t.Errorf("%s: err %v, output:\n%s", name, err, out)
		}
		if strings.Contains(string(out), dummyKey) {
			t.Errorf("%s: the output shows the key:\n%s", name, out)
		}
	}
}
