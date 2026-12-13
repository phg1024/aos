//go:build unix

package cmdgroup

import (
	"errors"
	"syscall"
)

// killGroup sends SIGKILL to process group pgid; a group already gone is no
// error.
func killGroup(pgid int) error {
	if err := syscall.Kill(-pgid, syscall.SIGKILL); err != nil && !errors.Is(err, syscall.ESRCH) {
		return err
	}
	return nil
}
