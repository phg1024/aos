//go:build darwin

package sandbox_test

import (
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"

	"aos/internal/sandbox"
)

// Without seccomp the helper refuses: the program is not run unfiltered.
func TestSocketFilterHelperRefusesHere(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command(self, sandbox.SocketFilterArg, "/bin/echo", "ran").CombinedOutput()
	var exit *exec.ExitError
	if !errors.As(err, &exit) || exit.ExitCode() != 126 || strings.Contains(string(out), "ran") {
		t.Errorf("the helper on macOS: %v %q", err, out)
	}
}
