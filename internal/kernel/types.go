package kernel

import (
	"errors"
	"fmt"
	"time"

	"aos/internal/capability"
)

type ProcessState string

const (
	StateReady    ProcessState = "ready"
	StateRunning  ProcessState = "running"
	StateBlocked  ProcessState = "blocked"
	StateSleeping ProcessState = "sleeping"
	StateExited   ProcessState = "exited"
)

var ErrInvalidTransition = errors.New("invalid process state transition")
var ErrProcessNotFound = errors.New("process not found")
var ErrProcessNotExited = errors.New("process has not exited")

// ErrProcessAlreadyExited is returned when Exit would change the status of a
// process that has already exited, or Transition would move it; exit is
// terminal.
var ErrProcessAlreadyExited = fmt.Errorf("%w: process already exited", ErrInvalidTransition)

// ErrExitRequiresStatus: only Exit, which records an exit status, may move a
// process to exited, so every exited process has a record Await can return.
var ErrExitRequiresStatus = fmt.Errorf("%w: only Exit can move a process to exited", ErrInvalidTransition)

// ErrReservedEventType: event types under ReservedEventPrefix are written by
// the kernel alone, so callers cannot log a false lifecycle event.
var ErrReservedEventType = errors.New("event type is reserved for the kernel")

// ErrSuperseded: an exited process already has a successor, so it cannot
// be recovered again; recover the successor instead.
var ErrSuperseded = errors.New("process already has a successor")

// ErrChainClosed: a closed process has no successor to come, so it cannot
// be recovered.
var ErrChainClosed = errors.New("process chain is closed")

// ErrBrokenChain: a superseded_by link leads nowhere or back on itself, which
// only a tampered or damaged state directory can show.
var ErrBrokenChain = errors.New("process chain is broken")

// ReservedEventPrefix marks the kernel's own lifecycle events.
const ReservedEventPrefix = "process."

type ExitStatus struct {
	Code      int    `json:"code"`
	Reason    string `json:"reason"`
	Retryable bool   `json:"retryable"`
	// Origin says who decided the exit: ExitOriginAgent for an agent's own
	// exit action, ExitOriginRuntime for one the agent runtime recorded (step
	// limit, budget, crash, cancel, errors), ExitOriginEngine for a workflow
	// root's. Empty is a record made before origins were named (run.started
	// exit_origin), or an exit another caller recorded. An agent cannot set
	// it: the runtime overwrites it at the one place it executes exit actions.
	Origin string `json:"origin,omitempty"`
	// Class sorts a runtime exit by what a restart could do about it.
	// ExitClassRefused marks a model call the endpoint refused for good;
	// empty is every other exit. Like Origin, an agent cannot set it.
	Class string `json:"class,omitempty"`
	// Checkpoint is the process's latest checkpoint when it exited, if any:
	// where a Recover would resume from.
	Checkpoint string `json:"checkpoint,omitempty"`
	// Stopped, on an exit aos reap recorded, says which of the process's
	// run commands its dead runner had left running and reap killed.
	Stopped string `json:"stopped,omitempty"`
	// DiedBy, on an exit aos reap recorded, is when, at the latest, the
	// process's dead runner was still alive (RFC 3339), from the runner's
	// last heartbeat: the time it ran after its last record ends there.
	DiedBy string `json:"died_by,omitempty"`
}

// Exit origins.
const (
	// ExitOriginAgent marks an exit the agent chose itself.
	ExitOriginAgent = "agent"
	// ExitOriginRuntime marks an exit the agent runtime recorded.
	ExitOriginRuntime = "runtime"
	// ExitOriginEngine marks a workflow root's exit, which the engine records.
	ExitOriginEngine = "engine"
)

// ExitClassRefused is the class of a retryable exit after a model call
// its driver refused for good: a wrong endpoint, model or key, a request
// the server refuses, a refusal, a prompt over the context window after
// the forced compaction. The same request is refused again, so a restart
// policy does not restart it; an operator, having fixed the cause, can
// still recover it.
const ExitClassRefused = "refused"

type ProcessSpec struct {
	ParentPID     string             `json:"parent_pid,omitempty"`
	Role          string             `json:"role"`
	Metadata      map[string]string  `json:"metadata,omitempty"`
	Mounts        []capability.Mount `json:"mounts,omitempty"`
	CapabilitySet capability.Set     `json:"capability_set"`
	// Delegable is authority the process may grant to children but not use.
	Delegable capability.Set `json:"delegable"`
}

type Process struct {
	PID           string             `json:"pid"`
	ParentPID     string             `json:"parent_pid,omitempty"`
	Role          string             `json:"role"`
	State         ProcessState       `json:"state"`
	Metadata      map[string]string  `json:"metadata,omitempty"`
	Mounts        []capability.Mount `json:"mounts,omitempty"`
	CapabilitySet capability.Set     `json:"capability_set"`
	Delegable     capability.Set     `json:"delegable"`
	CreatedAt     time.Time          `json:"created_at"`
	UpdatedAt     time.Time          `json:"updated_at"`
	ExitStatus    *ExitStatus        `json:"exit_status,omitempty"`
	// SupersededBy is the process that took over this exited one's work,
	// set by Supersede in the same transaction that spawned it, so an
	// exited process has at most one successor.
	SupersededBy string `json:"superseded_by,omitempty"`
	// Closed says no successor will come for this retryable exit: the
	// restart policy declined it or an operator closed it. Set by Close.
	Closed bool `json:"closed,omitempty"`
	// LastEventID is the event that produced this record; the event log is
	// authoritative and the table is repaired from events after it.
	LastEventID string `json:"last_event_id,omitempty"`
}

// ChainEnded reports whether the process chain ending in p is over: p has
// exited and nothing can take over from it. It exited with code 0 or for
// good, or its retryable exit was closed. A retryable exit nobody has closed
// or recovered leaves the chain open, and a superseded process is not the end
// of its chain.
func (p Process) ChainEnded() bool {
	if p.State != StateExited || p.SupersededBy != "" {
		return false
	}
	return p.ExitStatus == nil || p.Closed || !p.ExitStatus.Retryable || p.ExitStatus.Code == 0
}

type Event struct {
	ID        string            `json:"id"`
	ProcessID string            `json:"process_id"`
	Type      string            `json:"type"`
	Timestamp time.Time         `json:"timestamp"`
	Data      map[string]string `json:"data,omitempty"`
}

func ValidateTransition(from, to ProcessState) error {
	if from == to {
		return nil
	}

	allowed := map[ProcessState]map[ProcessState]bool{
		StateReady: {
			StateRunning:  true,
			StateBlocked:  true,
			StateSleeping: true,
			StateExited:   true,
		},
		StateRunning: {
			StateReady:    true,
			StateBlocked:  true,
			StateSleeping: true,
			StateExited:   true,
		},
		StateBlocked: {
			StateReady:   true,
			StateRunning: true,
			StateExited:  true,
		},
		StateSleeping: {
			StateReady:   true,
			StateRunning: true,
			StateExited:  true,
		},
		StateExited: {},
	}

	if !allowed[from][to] {
		return ErrInvalidTransition
	}

	return nil
}
