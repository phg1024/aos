//go:build darwin

package cmdgroup

import (
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// lstartLayout is ps's lstart in the C locale.
const lstartLayout = "Mon Jan _2 15:04:05 2006"

// ps lists processes with pid, process group, state and start time (to the
// second, which is all macOS's ps gives), leaving out its own process.
func ps(args ...string) (map[int]Proc, error) {
	cmd := exec.Command("/bin/ps", append(args, "-o", "pid=,pgid=,stat=,lstart=")...)
	cmd.Env = append(os.Environ(), "LC_ALL=C")
	out, err := cmd.Output()
	if err != nil && len(out) == 0 {
		return nil, err
	}
	self := -1
	if cmd.Process != nil {
		self = cmd.Process.Pid
	}
	table := map[int]Proc{}
	for _, line := range strings.Split(string(out), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 8 {
			continue
		}
		pid, err1 := strconv.Atoi(fields[0])
		pgid, err2 := strconv.Atoi(fields[1])
		started, err3 := time.ParseInLocation(lstartLayout, strings.Join(fields[3:8], " "), time.Local)
		if err1 != nil || err2 != nil || err3 != nil || pid == self {
			continue
		}
		table[pid] = Proc{PID: pid, PGID: pgid, StartTime: started.Unix(), Zombie: strings.HasPrefix(fields[2], "Z")}
	}
	return table, nil
}

func identity(pid int) (Proc, error) {
	table, err := ps("-p", strconv.Itoa(pid))
	if err != nil {
		return Proc{}, err
	}
	p, ok := table[pid]
	if !ok {
		return Proc{}, fmt.Errorf("process %d is not running", pid)
	}
	return p, nil
}

// Table is every process ps shows now.
func Table() (map[int]Proc, error) { return ps("-A") }
