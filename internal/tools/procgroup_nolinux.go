//go:build !linux

package tools

import "syscall"

// setParentDeathSignal does nothing here: there is no parent-death signal
// outside Linux. aos reap stops what a dead runner left (cmdgroup).
func setParentDeathSignal(*syscall.SysProcAttr) {}

func lockStartingThread() func() { return func() {} }
