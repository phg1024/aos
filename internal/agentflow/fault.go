package agentflow

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"

	"aos/internal/runtime"
	"aos/internal/tools"
)

// Fault injection (Ch 16 G9). One fault kind: kill_after_write:N kills the
// Nth process of the target agent to write a file, counted in the order of
// their first writes, at its first step after that write, as a kill would:
// no further checkpoint, exit 137, retryable from its last step's
// checkpoint. Only fresh spawns of the target count; a process that never
// writes is never counted, so the fault cannot be spent on a worker that
// had nothing to do (ch16-smoke-2: F1's first worker wrote nothing, and the
// fault, then armed on spawn #1, never fired). The target is the workers'
// agent when the workflow has workers, else the entry agent. It fires once
// a run; a successor recovered from the killed process is not the target.
// The fault.injected event records both counts: spawn, the killed
// process's place in spawn order, and writer, its place among writers
// (N). A workflow takes a fault only if it allows faults.

// FaultEnv is the environment variable aos run reads a fault from.
const FaultEnv = "AOS_FAULT"

// FaultInjectedEvent is recorded on the killed process.
const FaultInjectedEvent = "fault.injected"

// FaultKillAfterWrite is the one fault kind.
const FaultKillAfterWrite = "kill_after_write"

// ErrFaultSpec is a fault that cannot be parsed or is not allowed.
var ErrFaultSpec = errors.New("fault")

// Fault is an armed fault.
type Fault struct {
	Kind string
	N    int
}

// ParseFault reads a fault ("kill_after_write:2"); empty is none.
func ParseFault(s string) (*Fault, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, nil
	}
	kind, n, ok := strings.Cut(s, ":")
	count, err := strconv.Atoi(n)
	if !ok || kind != FaultKillAfterWrite || err != nil || count < 1 {
		return nil, fmt.Errorf("%w: %q is not %s:N with N ≥ 1", ErrFaultSpec, s, FaultKillAfterWrite)
	}
	return &Fault{Kind: kind, N: count}, nil
}

func (f *Fault) String() string {
	if f == nil {
		return "none"
	}
	return fmt.Sprintf("%s:%d", f.Kind, f.N)
}

// faultTarget is the agent a fault is armed against.
func faultTarget(spec WorkflowSpec) string {
	if spec.Workers != nil {
		return spec.Workers.Agent
	}
	return spec.EntryAgent
}

// faultState is a run's armed fault: the target's fresh spawns in order,
// those that have written in the order of their first writes, the process
// armed (the Nth writer), and whether it fired.
type faultState struct {
	fault  Fault
	target string

	mu      sync.Mutex
	spawns  map[string]int  // pid -> place in spawn order, from 1
	writers map[string]bool // pids that have written
	armed   string          // the Nth writer, killed at its next step
	fired   bool
}

// spawn notes a fresh spawn of agentID, if it is the target.
func (f *faultState) spawn(agentID, pid string) {
	if f == nil || agentID != f.target {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.spawns == nil {
		f.spawns = map[string]int{}
	}
	f.spawns[pid] = len(f.spawns) + 1
}

// toolResult notes a write by pid (a file tool's, or files a command
// changed in the workspace) and arms the fault on pid if it is the Nth
// spawn of the target to write.
func (f *faultState) toolResult(pid string, result tools.Result) {
	if f == nil {
		return
	}
	wrote := result.Tool == "write_file" || result.Tool == "edit_file"
	if c := result.Changes; c != nil && (len(c.Created) > 0 || len(c.Modified) > 0 || len(c.Deleted) > 0 || c.More > 0) {
		wrote = true
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, target := f.spawns[pid]; !wrote || !target || f.writers[pid] {
		return
	}
	if f.writers == nil {
		f.writers = map[string]bool{}
	}
	f.writers[pid] = true
	if len(f.writers) == f.fault.N {
		f.armed = pid
	}
}

// beforeStep kills the armed process at its first step after a write.
func (e *Engine) faultBeforeStep(agentID string) func(pid string, step int) error {
	f := e.faults
	if f == nil {
		return nil
	}
	return func(pid string, step int) error {
		f.mu.Lock()
		fire := !f.fired && f.armed != "" && pid == f.armed
		if fire {
			f.fired = true
		}
		spawn := f.spawns[pid]
		f.mu.Unlock()
		if !fire {
			return nil
		}
		reason := fmt.Sprintf("by fault injection (%s, %s spawn #%d, writer #%d, before step %d)", f.fault.String(), f.target, spawn, f.fault.N, step)
		event, _ := e.Kernel.RecordEvent(pid, FaultInjectedEvent, map[string]string{
			"fault": f.fault.String(), "agent_id": agentID, "spawn": strconv.Itoa(spawn), "writer": strconv.Itoa(f.fault.N), "step": strconv.Itoa(step),
		})
		e.emitKernelTrace(agentID, pid, "fault", reason, event.ID)
		return fmt.Errorf("%w: %s", runtime.ErrKilled, reason)
	}
}
