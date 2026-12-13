//go:build unix

package tools

import (
	"os/exec"
	"syscall"
)

// isolateProcessGroup runs the command in its own process group and makes
// context cancellation kill the whole group, so grandchildren spawned by
// `sh -c` cannot outlive the timeout and hold the output pipes open. On
// Linux the first process also dies with its runner (setParentDeathSignal).
func isolateProcessGroup(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	setParentDeathSignal(cmd.SysProcAttr)
	cmd.Cancel = func() error {
		return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
	}
}

// stopProcessGroup kills what is left of the command's process group once
// the command has returned, as a timeout does, and says whether anything
// was. A process that left the group (setsid) is not reached here.
func stopProcessGroup(cmd *exec.Cmd) bool {
	if cmd.Process == nil {
		return false
	}
	return syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) == nil
}
