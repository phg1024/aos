//go:build linux

package tools_test

import (
	"os/exec"
	"strings"
	"testing"

	"aos/internal/capability"
	"aos/internal/tools"
)

// A confined command cannot leave the process group the run tool kills
// when the call returns: setsid and setpgid are refused, so no process it
// starts can run on past its call, its agent, or into integrate (Ch 16
// G3-G7 review).
func TestRunCannotLeaveItsProcessGroup(t *testing.T) {
	commands := map[string]string{
		"setsid": "setsid sleep 30 > /dev/null 2>&1; echo status=$?",
	}
	if _, err := exec.LookPath("python3"); err == nil {
		commands["setpgid"] = `python3 -c 'import os
try:
    os.setpgid(0, 0)
    print("status=0")
except PermissionError:
    print("status=EPERM")'`
	}
	for name, command := range commands {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			result, err := tools.NewRuntime().Execute(tools.Request{
				Tool:          "run",
				Args:          map[string]string{"command": command},
				Mounts:        []capability.Mount{{Name: "workspace", HostPath: root}},
				CapabilitySet: capability.Set{Tools: []string{"run"}, ReadPaths: []string{root}, WritePaths: []string{root}},
			})
			if err != nil {
				t.Fatal(err)
			}
			if result.Output["confinement"] != "sandbox" || strings.Contains(result.Output["stdout"], "status=0") || !strings.Contains(result.Output["stdout"], "status=") {
				t.Fatalf("output %v", result.Output)
			}
			if _, ok := result.Output["background"]; ok {
				t.Fatalf("something was left running: %v", result.Output)
			}
		})
	}
}
