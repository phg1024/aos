package tools

import (
	"errors"
	"fmt"
	"os/exec"

	"aos/internal/cmdgroup"
)

// recordGroup writes the record of a started run command's process group
// to r.CommandGroups and returns what removes it. Nothing is recorded where
// identities cannot be read (cmdgroup.ErrUnsupported). A record that cannot
// be written fails the call, and the command is killed before it returns:
// a command that may outlive its runner unseen does not run.
func (r *Runtime) recordGroup(cmd *exec.Cmd, req Request, command string) (func(), error) {
	if r.CommandGroups == "" || cmd.Process == nil {
		return nil, nil
	}
	rec, err := cmdgroup.Identify(cmd.Process.Pid, req.PID, echoedCommand(command))
	if err == nil {
		var forget func()
		if forget, err = cmdgroup.Write(r.CommandGroups, rec); err == nil {
			return forget, nil
		}
	} else if errors.Is(err, cmdgroup.ErrUnsupported) {
		return nil, nil
	}
	stopProcessGroup(cmd)
	_ = cmd.Wait()
	return nil, fmt.Errorf("run refused: its process group could not be put on record: %w", err)
}
