// Package statedir guards a state directory shared by aos runs. One run at
// a time (aos run --workflow, aos-tui) holds its lock; a run that is gone
// may have left processes with no exit record, which Reap closes so they
// can be recovered instead of looking live forever.
package statedir

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"aos/internal/artifact"
	"aos/internal/cmdgroup"
	"aos/internal/filelock"
	"aos/internal/kernel"
)

// ErrInUse means another run holds the state directory's lock.
var ErrInUse = errors.New("state directory is in use by another aos run")

// ErrLockUnsupported means file locks do not coordinate processes on this
// platform, so whether a run is alive cannot be told.
var ErrLockUnsupported = errors.New("state directory locks are not supported on this platform")

// OrphanReason is the exit reason Reap records.
const OrphanReason = "orphaned: owning run is gone"

// LockPath is the lock file of dir, beside it.
func LockPath(dir string) string { return filepath.Clean(dir) + ".lock" }

// HeartbeatInterval is how often a run's lock note records that the run
// is alive (alive_at). A run killed outright records nothing of its end,
// so its last heartbeat is the latest anchored time it was alive, and it
// died within one interval after: aos reap records that bound on the
// exits it closes (kernel.ExitStatus.DiedBy), and the run's time account
// counts up to it, a call in flight at the kill included.
var HeartbeatInterval = 5 * time.Second

// aliveLayout is alive_at's format: fixed width, so each heartbeat
// rewrites the note in place at the same length.
const aliveLayout = "2006-01-02T15:04:05.000000000Z"

// Lock takes dir's lock for a run, or fails with ErrInUse, and notes who
// holds it in the lock file: its pid, when it started, and, every
// HeartbeatInterval until the release, that it is still alive.
func Lock(dir string) (func(), error) {
	return lock(dir, true)
}

// lock takes dir's lock; heartbeat keeps alive_at current while it is held.
func lock(dir string, heartbeat bool) (func(), error) {
	held, err := filelock.TryAcquire(LockPath(dir))
	if errors.Is(err, filelock.ErrLocked) {
		return nil, fmt.Errorf("%w: %s", ErrInUse, dir)
	}
	if err != nil {
		return nil, err
	}
	file := held.File()
	started := time.Now().UTC()
	note := func(now time.Time) string {
		return fmt.Sprintf("pid=%d\nstarted_at=%s\nheartbeat=%s\nalive_at=%s\n", os.Getpid(), started.Format(time.RFC3339),
			HeartbeatInterval, now.UTC().Format(aliveLayout))
	}
	if file.Truncate(0) != nil {
		return held.Release, nil
	}
	_, _ = file.WriteAt([]byte(note(started)), 0)
	if !heartbeat || HeartbeatInterval <= 0 {
		return held.Release, nil
	}
	stop, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		ticker := time.NewTicker(HeartbeatInterval)
		defer ticker.Stop()
		for {
			select {
			case <-stop:
				return
			case now := <-ticker.C:
				_, _ = file.WriteAt([]byte(note(now)), 0)
			}
		}
	}()
	var once sync.Once
	return func() {
		once.Do(func() {
			close(stop)
			<-done
			held.Release()
		})
	}, nil
}

// DiedBy is, from a dead run's lock note, the latest it can have been
// alive: its last heartbeat plus its interval. False for a note with no
// heartbeat (a run from before heartbeats, or a note cut short).
func DiedBy(note []byte) (time.Time, bool) {
	var alive time.Time
	var interval time.Duration
	for _, line := range strings.Split(string(note), "\n") {
		name, value, _ := strings.Cut(strings.TrimSpace(line), "=")
		switch name {
		case "alive_at":
			alive, _ = time.Parse(aliveLayout, value)
		case "heartbeat":
			interval, _ = time.ParseDuration(value)
		}
	}
	if alive.IsZero() || interval <= 0 {
		return time.Time{}, false
	}
	return alive.Add(interval), true
}

// InUse reports whether a run holds dir's lock now. It is false where locks
// are unsupported, since nothing can be known.
func InUse(dir string) (bool, error) {
	if !filelock.Supported {
		return false, nil
	}
	if _, err := os.Stat(LockPath(dir)); errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	held, err := filelock.TryAcquire(LockPath(dir))
	if errors.Is(err, filelock.ErrLocked) {
		return true, nil
	}
	if err != nil {
		return false, err
	}
	held.Release()
	return false, nil
}

// LatestCheckpoints maps each producer PID to its newest checkpoint.
func LatestCheckpoints(dir string) (map[string]string, error) {
	latest := map[string]string{}
	artifactsDir := filepath.Join(dir, "artifacts")
	if _, err := os.Stat(filepath.Join(artifactsDir, "index.json")); errors.Is(err, os.ErrNotExist) {
		return latest, nil
	}
	store, err := artifact.New(artifactsDir)
	if err != nil {
		return nil, err
	}
	records, err := store.List()
	if err != nil {
		return nil, err
	}
	for _, record := range records {
		if record.Type == "checkpoint" && Newer(record.ID, latest[record.ProducerPID]) {
			latest[record.ProducerPID] = record.ID
		}
	}
	return latest, nil
}

// Newer compares IDs such as "art-000042" by number.
func Newer(id, than string) bool {
	if than == "" {
		return true
	}
	return idNumber(id) > idNumber(than)
}

func idNumber(id string) int {
	if i := strings.LastIndex(id, "-"); i >= 0 {
		n, _ := strconv.Atoi(id[i+1:])
		return n
	}
	return 0
}

// Reap is ReapAll's PIDs.
func Reap(dir string) ([]string, error) {
	reaped, err := ReapAll(dir)
	return reaped.Processes, err
}

// Reaped is what ReapAll did.
type Reaped struct {
	// Processes are the PIDs it exited, children before parents.
	Processes []string
	// Stopped are the run commands' process groups it killed.
	Stopped []cmdgroup.Stopped
}

// StopWait is how long Reap waits for a killed command group to be gone.
const StopWait = 10 * time.Second

// ReapAll closes what a dead run left, provided no run holds dir.
//
// First the run's commands: every process group the runner put on record
// (cmdgroup) and never stopped is killed, if it still runs and passes the
// identity check, and its record removed. A group that cannot be stopped
// fails Reap before any exit is recorded, so aos recover keeps refusing.
//
// Then the processes: every one with no exit record gets a retryable
// runtime-origin exit naming its latest checkpoint, so Recover can pick it
// up; its exit's Stopped says which of its command groups were killed, and
// its DiedBy when, at the latest, the dead run was still alive (DiedBy of
// the lock note), so the time it ran after its last record still counts.
// Reap is no runner: it keeps no heartbeat, and the lock file goes on
// naming the run that held dir last, which aos recover records.
func ReapAll(dir string) (Reaped, error) {
	var out Reaped
	if !filelock.Supported {
		return out, ErrLockUnsupported
	}
	note, noteErr := os.ReadFile(LockPath(dir))
	release, err := lock(dir, false)
	if err != nil {
		return out, err
	}
	defer release()
	if noteErr == nil {
		defer os.WriteFile(LockPath(dir), note, 0o644)
	}
	kernelDir := filepath.Join(dir, "kernel")
	if _, err := os.Stat(filepath.Join(kernelDir, "processes.json")); err != nil {
		return out, fmt.Errorf("%s is not an aos state directory: %w", dir, err)
	}
	k, err := kernel.New(kernelDir)
	if err != nil {
		return out, err
	}
	processes, err := k.Processes()
	if err != nil {
		return out, err
	}
	checkpoints, err := LatestCheckpoints(dir)
	if err != nil {
		return out, err
	}
	groups, err := cmdgroup.List(cmdgroup.Dir(dir))
	if err != nil {
		return out, err
	}
	stoppedBy := map[string][]string{}
	for _, rec := range groups {
		stopped, err := cmdgroup.Stop(rec, StopWait)
		if err != nil {
			return out, fmt.Errorf("reap: the run command of %s (%q) left running: %w", rec.Owner, rec.Command, err)
		}
		if err := cmdgroup.Remove(cmdgroup.Dir(dir), rec); err != nil {
			return out, err
		}
		if stopped.Processes > 0 {
			out.Stopped = append(out.Stopped, stopped)
			stoppedBy[rec.Owner] = append(stoppedBy[rec.Owner], DescribeStopped(stopped))
		}
	}
	diedBy := ""
	if at, ok := DiedBy(note); ok && noteErr == nil {
		diedBy = at.Format(time.RFC3339Nano)
	}
	sort.Slice(processes, func(i, j int) bool { return processes[i].PID > processes[j].PID })
	for _, process := range processes {
		if process.State == kernel.StateExited {
			continue
		}
		status := kernel.ExitStatus{Code: 1, Reason: OrphanReason, Retryable: true, Checkpoint: checkpoints[process.PID],
			Stopped: strings.Join(stoppedBy[process.PID], "; "), DiedBy: diedBy}
		if _, err := k.Exit(process.PID, status); err != nil {
			return out, fmt.Errorf("reap %s: %w", process.PID, err)
		}
		out.Processes = append(out.Processes, process.PID)
	}
	return out, nil
}

// DescribeStopped says what Reap killed of one command group.
func DescribeStopped(s cmdgroup.Stopped) string {
	return fmt.Sprintf("killed run command group %d (%d processes): %s", s.Record.PGID, s.Processes, s.Record.Command)
}

// LiveCommands are the run command groups of dir that are on record and
// still running: what a dead runner left, before aos reap stops it.
func LiveCommands(dir string) ([]cmdgroup.Record, error) {
	return cmdgroup.Live(cmdgroup.Dir(dir))
}
