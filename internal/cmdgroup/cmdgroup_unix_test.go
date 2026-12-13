//go:build linux || darwin

package cmdgroup_test

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"aos/internal/cmdgroup"
)

// group starts command in a process group of its own, as the run tool does,
// and returns its record; the test kills what is left at its end.
func group(t *testing.T, command string) (*exec.Cmd, cmdgroup.Record) {
	t.Helper()
	cmd := exec.Command("/bin/sh", "-c", command)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	go cmd.Wait()
	t.Cleanup(func() { syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) })
	rec, err := cmdgroup.Identify(cmd.Process.Pid, "pid-000002", command)
	if err != nil {
		t.Fatal(err)
	}
	return cmd, rec
}

func members(t *testing.T, rec cmdgroup.Record) ([]int, bool) {
	t.Helper()
	table, err := cmdgroup.Table()
	if err != nil {
		t.Fatal(err)
	}
	return cmdgroup.Members(rec, table)
}

// waitFor polls cond for up to five seconds.
func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestRecordsAreWrittenListedAndRemoved(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "commands")
	_, rec := group(t, "sleep 30")
	if rec.PGID <= 1 || rec.StartTime == 0 || rec.Owner != "pid-000002" || rec.Runner != os.Getpid() {
		t.Fatalf("record %+v", rec)
	}
	forget, err := cmdgroup.Write(dir, rec)
	if err != nil {
		t.Fatal(err)
	}
	listed, err := cmdgroup.List(dir)
	if err != nil || len(listed) != 1 || listed[0].PGID != rec.PGID || listed[0].StartTime != rec.StartTime {
		t.Fatalf("listed %+v, %v", listed, err)
	}
	if live, err := cmdgroup.Live(dir); err != nil || len(live) != 1 {
		t.Fatalf("live %+v, %v", live, err)
	}
	forget()
	if listed, err := cmdgroup.List(dir); err != nil || len(listed) != 0 {
		t.Fatalf("after forget %+v, %v", listed, err)
	}
	long, _ := cmdgroup.Identify(rec.PGID, "p", strings.Repeat("x", 500))
	if len(long.Command) != cmdgroup.CommandChars {
		t.Fatalf("command kept %d characters", len(long.Command))
	}
	if err := os.WriteFile(filepath.Join(dir, "7.json"), []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := cmdgroup.List(dir); err == nil {
		t.Fatal("a record that does not parse was listed")
	}
}

// Stop kills the whole group, the leader and what it started.
func TestStopKillsTheGroup(t *testing.T) {
	_, rec := group(t, "sleep 30 & sleep 30; wait")
	waitFor(t, "three members", func() bool { m, _ := members(t, rec); return len(m) == 3 })
	stopped, err := cmdgroup.Stop(rec, 5*time.Second)
	if err != nil || stopped.Processes != 3 || stopped.Reused {
		t.Fatalf("stop %+v, %v", stopped, err)
	}
	if m, _ := members(t, rec); len(m) != 0 {
		t.Fatalf("left %v", m)
	}
	// Gone is gone: nothing to stop, no error.
	if again, err := cmdgroup.Stop(rec, time.Second); err != nil || again.Processes != 0 {
		t.Fatalf("second stop %+v, %v", again, err)
	}
}

// The leader exited and left a child in the group (an adapter's pi): the
// child is still the group's, and Stop kills it.
func TestAGroupOutlivesItsLeader(t *testing.T) {
	cmd, rec := group(t, "sleep 30 & exit 0")
	waitFor(t, "the leader to exit", func() bool {
		return cmd.ProcessState != nil || syscall.Kill(cmd.Process.Pid, 0) != nil
	})
	m, reused := members(t, rec)
	if len(m) != 1 || reused {
		t.Fatalf("members %v reused %v", m, reused)
	}
	child := m[0]
	if stopped, err := cmdgroup.Stop(rec, 5*time.Second); err != nil || stopped.Processes != 1 {
		t.Fatalf("stop %+v, %v", stopped, err)
	}
	if syscall.Kill(child, 0) == nil {
		t.Fatalf("child %d still runs", child)
	}
}

// A record whose leader's pid now names a process with another start time
// is someone else's: nothing is signalled.
func TestAReusedPidIsNeverSignalled(t *testing.T) {
	_, rec := group(t, "sleep 30")
	reused := rec
	reused.StartTime -= 5 // the record's process started earlier: this pid was reused since
	m, isReused := members(t, reused)
	if len(m) != 0 || !isReused {
		t.Fatalf("reused record: members %v reused %v", m, isReused)
	}
	stopped, err := cmdgroup.Stop(reused, time.Second)
	if err != nil || stopped.Processes != 0 || !stopped.Reused {
		t.Fatalf("stop %+v, %v", stopped, err)
	}
	if syscall.Kill(rec.PGID, 0) != nil {
		t.Fatal("the live process was signalled")
	}
	// Another boot's record matches nothing.
	other := rec
	other.Boot = "another-boot"
	if m, _ := members(t, other); len(m) != 0 {
		t.Fatalf("another boot's record matched %v", m)
	}
}
