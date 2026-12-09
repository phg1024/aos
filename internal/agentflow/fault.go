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
// Nth process of the target agent, by spawn order, at its first step after
// it wrote a file, as a kill would: no further checkpoint, exit 137,
// retryable from its last step's checkpoint. The target is the workers'
// agent when the workflow has workers, else the entry agent. It fires
// once a run; a successor recovered from the killed process is not the
// target. A workflow takes a fault only if it allows faults.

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

// faultState is a run's armed fault: which spawn of the target it kills,
// which process that is, whether it has written, and whether it fired.
type faultState struct {
	fault  Fault
	target string

	mu      sync.Mutex
	spawned int
	armed   string
	wrote   bool
	fired   bool
}

// spawned counts a fresh spawn of agentID and arms the fault on pid if it
// is the Nth of the target.
func (f *faultState) spawn(agentID, pid string) {
	if f == nil || agentID != f.target {
		return
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.spawned++
	if f.spawned == f.fault.N {
		f.armed = pid
	}
}

// toolResult notes a write by pid: a file tool's, or files a command
// changed in the workspace.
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
	if wrote && pid == f.armed {
		f.wrote = true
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
		fire := !f.fired && f.wrote && pid == f.armed
		if fire {
			f.fired = true
		}
		f.mu.Unlock()
		if !fire {
			return nil
		}
		reason := fmt.Sprintf("by fault injection (%s, %s #%d, before step %d)", f.fault.String(), f.target, f.fault.N, step)
		event, _ := e.Kernel.RecordEvent(pid, FaultInjectedEvent, map[string]string{
			"fault": f.fault.String(), "agent_id": agentID, "spawn": strconv.Itoa(f.fault.N), "step": strconv.Itoa(step),
		})
		e.emitKernelTrace(agentID, pid, "fault", reason, event.ID)
		return fmt.Errorf("%w: %s", runtime.ErrKilled, reason)
	}
}
