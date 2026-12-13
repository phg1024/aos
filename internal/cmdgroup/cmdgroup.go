// Package cmdgroup keeps a record of each run command's process group in
// the state directory while the command runs, so that what a dead runner
// left running can be found and stopped.
//
// The run tool starts every command in a process group of its own and
// kills the group when the call returns or times out (tools/procgroup_unix.go).
// A runner that dies (SIGKILL, a crash) never gets there: its commands go on
// running, calling a model, writing the workspace, and aos recover would
// start a second copy beside them. So the tool writes a Record when a
// command starts and removes it when the call has stopped the group. A
// record that is still there names a group the runner may have left: aos
// reap stops it (Stop), and aos recover refuses while one is alive (Live).
//
// A pid can be reused, so a record is matched to the processes running now
// by identity, never by number alone:
//   - the leader (pid == pgid) still running with another start time means
//     the number was reused: the group is not ours, and nothing is signalled;
//   - otherwise the group's members are the live processes in that process
//     group (zombies excluded) that started no earlier than the leader did,
//     in the same boot and, on Linux, in the leader's session. A process group
//     lives in one session, and a confined command cannot leave its session or
//     its group (sandbox/filter.go denies setsid and setpgid), so a group with
//     the same number in another session is someone else's.
//
// Linux reads /proc; macOS asks ps. Elsewhere nothing is recorded.
package cmdgroup

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// ErrUnsupported means this platform cannot tell a process's identity.
var ErrUnsupported = errors.New("process identities are not available on this platform")

// Record is one run command's process group, written when the command
// starts.
type Record struct {
	// PGID is the group, which is also its leader's pid.
	PGID int `json:"pgid"`
	// Boot and StartTime identify the leader: on Linux the boot ID and the
	// start time in clock ticks since boot (/proc/<pid>/stat), on macOS no
	// boot and the start time in Unix seconds.
	Boot      string `json:"boot,omitempty"`
	StartTime int64  `json:"start_time"`
	// Session is the leader's session on Linux, 0 elsewhere.
	Session int `json:"session,omitempty"`
	// Owner is the kernel PID of the process whose run started the command.
	Owner string `json:"owner"`
	// Command is the command as the run echoed it, cut to CommandChars.
	Command string `json:"command"`
	// StartedAt is when the command started; Runner is the aos process
	// that started it.
	StartedAt time.Time `json:"started_at"`
	Runner    int       `json:"runner_pid"`
}

// CommandChars is how much of a command a record keeps.
const CommandChars = 200

// Proc is one running process, as Table sees it.
type Proc struct {
	PID, PGID, Session int
	Boot               string
	StartTime          int64
	Zombie             bool
}

// Dir is where a state directory's records live.
func Dir(stateDir string) string { return filepath.Join(stateDir, "commands") }

func recordPath(dir string, pgid int) string {
	return filepath.Join(dir, strconv.Itoa(pgid)+".json")
}

// Identify returns the record of the group pid leads, for owner's command:
// its identity read now. ErrUnsupported where identities cannot be read.
func Identify(pid int, owner, command string) (Record, error) {
	p, err := identity(pid)
	if err != nil {
		return Record{}, err
	}
	if len(command) > CommandChars {
		command = command[:CommandChars-3] + "..."
	}
	return Record{PGID: pid, Boot: p.Boot, StartTime: p.StartTime, Session: p.Session, Owner: owner,
		Command: command, StartedAt: time.Now().UTC(), Runner: os.Getpid()}, nil
}

// Write puts rec in dir, made if missing, and returns what removes it.
func Write(dir string, rec Record) (func(), error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, err
	}
	raw, err := json.Marshal(rec)
	if err != nil {
		return nil, err
	}
	path := recordPath(dir, rec.PGID)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, append(raw, '\n'), 0o600); err != nil {
		return nil, err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return nil, err
	}
	return func() { _ = os.Remove(path) }, nil
}

// Remove deletes rec's file from dir.
func Remove(dir string, rec Record) error {
	err := os.Remove(recordPath(dir, rec.PGID))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

// List reads dir's records, by group. A missing dir has none. A file that
// does not parse is an error: a record that cannot be read cannot be
// checked.
func List(dir string) ([]Record, error) {
	entries, err := os.ReadDir(dir)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var out []Record
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			return nil, err
		}
		var rec Record
		if err := json.Unmarshal(raw, &rec); err != nil || rec.PGID <= 1 {
			return nil, fmt.Errorf("run command record %s does not parse", entry.Name())
		}
		out = append(out, rec)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].PGID < out[j].PGID })
	return out, nil
}

// Members are the live processes of rec's group in table, by the identity
// rules of the package comment; reused says the leader's pid now belongs to
// another process, so the group is gone.
func Members(rec Record, table map[int]Proc) (members []int, reused bool) {
	if leader, ok := table[rec.PGID]; ok && (leader.Boot != rec.Boot || leader.StartTime != rec.StartTime) {
		return nil, true
	}
	for pid, p := range table {
		if p.PGID != rec.PGID || p.Zombie || p.Boot != rec.Boot || p.StartTime < rec.StartTime {
			continue
		}
		if rec.Session != 0 && p.Session != rec.Session {
			continue
		}
		members = append(members, pid)
	}
	sort.Ints(members)
	return members, false
}

// Live are the records in dir whose groups still have live members.
func Live(dir string) ([]Record, error) {
	records, err := List(dir)
	if err != nil || len(records) == 0 {
		return nil, err
	}
	table, err := Table()
	if err != nil {
		return nil, err
	}
	var live []Record
	for _, rec := range records {
		if members, _ := Members(rec, table); len(members) > 0 {
			live = append(live, rec)
		}
	}
	return live, nil
}

// Stopped is what Stop did to one record's group.
type Stopped struct {
	Record Record
	// Processes is how many of its processes were running and are now gone.
	Processes int
	// Reused says the leader's pid belongs to another process now: nothing
	// was signalled.
	Reused bool
}

// Stop kills rec's group if it still has members, and waits up to wait for
// them to be gone. It signals only a group that passes the identity check.
func Stop(rec Record, wait time.Duration) (Stopped, error) {
	table, err := Table()
	if err != nil {
		return Stopped{Record: rec}, err
	}
	members, reused := Members(rec, table)
	if len(members) == 0 {
		return Stopped{Record: rec, Reused: reused}, nil
	}
	if err := killGroup(rec.PGID); err != nil {
		return Stopped{Record: rec}, fmt.Errorf("signal process group %d: %w", rec.PGID, err)
	}
	deadline := time.Now().Add(wait)
	for {
		table, err := Table()
		if err != nil {
			return Stopped{Record: rec}, err
		}
		left, _ := Members(rec, table)
		if len(left) == 0 {
			return Stopped{Record: rec, Processes: len(members)}, nil
		}
		if time.Now().After(deadline) {
			return Stopped{Record: rec}, fmt.Errorf("process group %d still has %d processes after SIGKILL", rec.PGID, len(left))
		}
		time.Sleep(20 * time.Millisecond)
	}
}
