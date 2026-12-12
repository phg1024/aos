package agentflow

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"aos/internal/capability"
	"aos/internal/tools"
)

// ErrNoConfinableRun is a workflow in which roles hold run and none of them
// could run confined here: every run would be refused, so the workflow is
// refused before anything is spawned or any model is called.
var ErrNoConfinableRun = errors.New("no role that holds run can run confined here")

// RunUnconfinableTrace is the trace kind that names a role whose run would be
// refused here, and why: at the workflow's start for each such role, and at
// each spawn of one.
const RunUnconfinableTrace = "run_unconfinable"

// holdsRun is whether a set's own tools include run (a delegable run is the
// child's, and checked at its spawn).
func holdsRun(set capability.Set) bool {
	return (capability.Evaluator{}).ToolAllowed("run", set)
}

// checkRunConfinement checks, for each agent in spec that holds run, whether
// its run could be confined here, with its spec's own mounts and capabilities
// (a delegating parent can only narrow them). It refuses the workflow
// (ErrNoConfinableRun, naming each role and why) when some role holds run and
// none can; otherwise it returns a line per role that cannot, for the trace.
func (e *Engine) checkRunConfinement(ctx context.Context, spec WorkflowSpec, req RunRequest) ([]string, error) {
	if e.Tools == nil {
		return nil, nil
	}
	holders := 0
	var refused []string
	for _, agent := range spec.Agents {
		set := agentCapabilities(agent, req)
		if !holdsRun(set) {
			continue
		}
		holders++
		err := e.Tools.CheckRun(ctx, tools.Request{Tool: "run", Mounts: agentMounts(agent, req), CapabilitySet: set, PID: "run-check-" + agent.ID})
		if err != nil {
			refused = append(refused, fmt.Sprintf("%s: %v", agent.ID, err))
		}
	}
	if holders > 0 && len(refused) == holders {
		return nil, fmt.Errorf("%w: workflow %s; nothing was run:\n  - %s", ErrNoConfinableRun, spec.Name, strings.Join(refused, "\n  - "))
	}
	return refused, nil
}

// traceSpawnConfinement traces a spawned process that holds run and could not
// run confined here, as it now stands (its own mounts and attenuated set),
// so the refusal is seen at its spawn and not first at its first run.
func (e *Engine) traceSpawnConfinement(agentID string, mounts []capability.Mount, set capability.Set, pid string) {
	if e.Tools == nil || !holdsRun(set) {
		return
	}
	if err := e.Tools.CheckRun(context.Background(), tools.Request{Tool: "run", Mounts: mounts, CapabilitySet: set, PID: pid}); err != nil {
		e.emitTrace(agentID, pid, RunUnconfinableTrace, err.Error())
	}
}
