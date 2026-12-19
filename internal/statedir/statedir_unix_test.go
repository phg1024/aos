//go:build unix

package statedir_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/kernel"
	"aos/internal/statedir"
)

// A live run's processes are not orphans: while the lock is held, InUse
// says so and Reap refuses.
func TestReapRefusesWhileARunHoldsTheLock(t *testing.T) {
	dir := t.TempDir()
	k, err := kernel.New(filepath.Join(dir, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	live, _ := k.Spawn(kernel.ProcessSpec{Role: "worker"})
	if inUse, err := statedir.InUse(dir); err != nil || inUse {
		t.Fatalf("never-locked dir in use = %v, %v", inUse, err)
	}
	release, err := statedir.Lock(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := statedir.Lock(dir); !errors.Is(err, statedir.ErrInUse) {
		t.Fatalf("second lock: %v", err)
	}
	if inUse, err := statedir.InUse(dir); err != nil || !inUse {
		t.Fatalf("locked dir in use = %v, %v", inUse, err)
	}
	if _, err := statedir.Reap(dir); !errors.Is(err, statedir.ErrInUse) {
		t.Fatalf("reap under a live run: %v", err)
	}
	if process, _ := k.Get(live.PID); process.State == kernel.StateExited {
		t.Fatal("a live run's process was reaped")
	}
	release()
	if inUse, _ := statedir.InUse(dir); inUse {
		t.Fatal("released dir still in use")
	}
	note, _ := os.ReadFile(statedir.LockPath(dir))
	reaped, err := statedir.Reap(dir)
	if err != nil || len(reaped) != 1 || reaped[0] != live.PID {
		t.Fatalf("reap after release = %v, %v", reaped, err)
	}
	// The lock file still names the run that held the directory, not reap.
	if after, _ := os.ReadFile(statedir.LockPath(dir)); len(note) == 0 || string(after) != string(note) {
		t.Fatalf("lock note %q, was %q", after, note)
	}
}

func TestReapRejectsNonStateDir(t *testing.T) {
	if _, err := statedir.Reap(t.TempDir()); err == nil {
		t.Fatal("expected an error for a directory without a kernel")
	}
}

// A run's lock note says it is alive every HeartbeatInterval while it holds
// the lock, rewritten in place, and stops when it lets go. aos reap puts
// the dead run's bound, its last heartbeat plus one interval, on every exit
// it records; a note with no heartbeat gives none.
func TestTheLockNoteKeepsAHeartbeatThatReapRecords(t *testing.T) {
	interval := statedir.HeartbeatInterval
	statedir.HeartbeatInterval = 50 * time.Millisecond
	defer func() { statedir.HeartbeatInterval = interval }()
	dir := t.TempDir()
	k, err := kernel.New(filepath.Join(dir, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	orphan, _ := k.Spawn(kernel.ProcessSpec{Role: "worker"})
	release, err := statedir.Lock(dir)
	if err != nil {
		t.Fatal(err)
	}
	first, _ := os.ReadFile(statedir.LockPath(dir))
	firstBy, ok := statedir.DiedBy(first)
	if !ok || !strings.Contains(string(first), "heartbeat=50ms\n") {
		t.Fatalf("first note %q", first)
	}
	var later []byte
	for deadline := time.Now().Add(5 * time.Second); ; {
		later, _ = os.ReadFile(statedir.LockPath(dir))
		if by, ok := statedir.DiedBy(later); ok && by.After(firstBy) {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("no heartbeat after %q", first)
		}
		time.Sleep(10 * time.Millisecond)
	}
	if len(later) != len(first) {
		t.Fatalf("a heartbeat changed the note's length: %q, was %q", later, first)
	}
	release()
	released, _ := os.ReadFile(statedir.LockPath(dir))
	time.Sleep(150 * time.Millisecond)
	if after, _ := os.ReadFile(statedir.LockPath(dir)); string(after) != string(released) {
		t.Fatal("a heartbeat after the release")
	}
	bound, _ := statedir.DiedBy(released)
	if _, err := statedir.Reap(dir); err != nil {
		t.Fatal(err)
	}
	status, _ := k.Await(orphan.PID)
	if status.DiedBy != bound.Format(time.RFC3339Nano) {
		t.Fatalf("reaped exit %+v, want died_by %s", status, bound.Format(time.RFC3339Nano))
	}
	if _, ok := statedir.DiedBy([]byte("pid=1\nstarted_at=2026-12-19T00:00:00Z\n")); ok {
		t.Fatal("a note from before heartbeats has no bound")
	}
}
