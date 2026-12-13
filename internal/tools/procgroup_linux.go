//go:build linux

package tools

import (
	"runtime"
	"syscall"
)

// setParentDeathSignal has the command's first process killed when the
// thread that started it exits, which, with lockStartingThread, is when its
// runner dies. It reaches that process only, not the rest of its group: the
// rest is what aos reap stops (cmdgroup).
func setParentDeathSignal(attr *syscall.SysProcAttr) { attr.Pdeathsig = syscall.SIGKILL }

// lockStartingThread holds the calling goroutine on its OS thread until the
// returned function is called. Pdeathsig fires when the thread that forked
// the child exits, not the process, and Go may end an idle thread; a locked
// one is kept until it is unlocked (or the process dies).
func lockStartingThread() func() {
	runtime.LockOSThread()
	return runtime.UnlockOSThread
}
