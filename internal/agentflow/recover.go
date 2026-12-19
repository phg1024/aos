package agentflow

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"time"

	"aos/internal/artifact"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/statedir"
)

// Continuing a run whose runner died (aos recover).
//
// A run's runner (aos run) can die without recording an exit: SIGKILL, a
// crash, a machine that went down. aos reap then exits what it left
// running, each process retryably from its latest checkpoint. Recover
// continues such a run in place: the run's root is superseded by a new
// root, recorded with a run.recovered event that names the dead root, the
// run.started it continues and the runner that held the state directory,
// and the entry agent is recovered from the checkpoint its reaped exit
// names, under the new root. From there the run goes on as aos run would
// have taken it: the entry agent's restart policy applies, its interrupted
// tool calls get today's tool_interrupted note, what it delegates again
// starts afresh (a re-delegation closes the old chain; a worker's
// assignment gets a new attempt), and the run ends with a verdict, a
// workflow summary and the root's exit.
//
// Budgets carry over, never reset: the entry agent's own from its
// checkpoint, as any Recover; the run's tokens, seconds and steps
// (max_run_steps) from the record (RecoveryPlan.Used).

// Kernel event and trace kind of a recovered run.
const (
	// RunRecoveredEvent is recorded on the new root before anything of the
	// run is recovered.
	RunRecoveredEvent = "run.recovered"
	// RecoveredTrace is the trace kind of the new root, and of the entry
	// agent's successor.
	RecoveredTrace = "recovered"
)

// Refusals of PlanRecovery and Engine.Recover. Each leaves the state
// directory as it was.
var (
	// ErrNoRun: the state directory holds no workflow run.
	ErrNoRun = errors.New("no workflow run to recover")
	// ErrNotReaped: the run still has processes that are not exited, so
	// its runner may be alive elsewhere or died with nobody reaping it.
	ErrNotReaped = errors.New("run is not reaped")
	// ErrRunEnded: the run's root has a recorded exit of its own.
	ErrRunEnded = errors.New("run has ended")
	// ErrRunChanged: the workflow, or the build's record of a run, is not
	// what the run was started with.
	ErrRunChanged = errors.New("run no longer matches its record")
	// ErrNotContinuable: the run's entry agent cannot be recovered, or the
	// run's budget is spent.
	ErrNotContinuable = errors.New("run cannot be continued")
)

// RecoveryPlan is what Recover continues, read from the state directory
// without changing it.
type RecoveryPlan struct {
	// Root is the tip of the run's root chain, reaped.
	Root kernel.Process
	// Roots are the run's root chain, oldest first: the root aos run
	// started and each one a recover put in its place.
	Roots []string
	// Started is the run's run.started event.
	Started kernel.Event
	// Recorded is the run_spec artifact's payload, and SpecID its ID.
	Recorded RunSpec
	SpecID   string
	SpecSHA  string
	// Settings are what run.started recorded: the budget, compaction and
	// retry policies the run goes on with.
	Settings RunSettings
	// Entry is the tip of the entry agent's chain, the process recovered.
	Entry kernel.Process
	// Used is what the run consumed before it died: Steps from the run's
	// step pool (each chain's latest checkpoint), Tokens and Seconds of
	// the run's own account (see RaiseTokens).
	Used runtime.Usage
	// Attempts is each worker assignment's last attempt.
	Attempts map[string]int
}

// RaiseTokens counts tokens the run's checkpoints do not: the model-call
// ledger's total for the run, which includes a step's call cut off by the
// kill. The larger count wins; a budget never comes back.
func (p *RecoveryPlan) RaiseTokens(tokens int) {
	p.Used.Tokens = max(p.Used.Tokens, tokens)
}

// PlanRecovery finds the latest run in the state directory behind k and
// store and checks that Recover can continue it with spec: the run was
// reaped, has not ended, still runs spec as recorded, and its entry agent
// can be recovered. It changes nothing.
func PlanRecovery(k *kernel.Kernel, store *artifact.Store, spec WorkflowSpec) (RecoveryPlan, error) {
	var plan RecoveryPlan
	processes, err := k.Processes()
	if err != nil {
		return plan, err
	}
	byPID := map[string]kernel.Process{}
	var tip kernel.Process
	for _, process := range processes {
		byPID[process.PID] = process
		if strings.HasPrefix(process.Role, "workflow:") && pidNumber(process.PID) > pidNumber(tip.PID) {
			tip = process
		}
	}
	if tip.PID == "" {
		return plan, fmt.Errorf("%w: no workflow root in the state directory", ErrNoRun)
	}
	plan.Root = tip
	for current, hops := tip.PID, 0; current != "" && hops < 64; hops++ {
		plan.Roots = append([]string{current}, plan.Roots...)
		current = byPID[current].Metadata["resumed_from"]
	}
	inRun := runProcesses(processes, plan.Roots)

	// Reaped: nothing of the run is left running.
	var live []string
	for _, process := range processes {
		if inRun[process.PID] && process.State != kernel.StateExited {
			live = append(live, process.PID+" ("+string(process.State)+")")
		}
	}
	if len(live) > 0 {
		return plan, fmt.Errorf("%w: run %s has %d %s not exited (%s); if its aos run is gone, run aos reap on the state directory first", ErrNotReaped, tip.PID, len(live), plural(len(live), "process", "processes"), strings.Join(live, ", "))
	}
	if status := tip.ExitStatus; status == nil || status.Reason != statedir.OrphanReason || !status.Retryable || tip.Closed {
		code, reason := 0, ""
		if status != nil {
			code, reason = status.Code, status.Reason
		}
		return plan, fmt.Errorf("%w: root %s exited %d (%s); only a run aos reap closed can be continued", ErrRunEnded, tip.PID, code, reason)
	}

	// The record: run.started and the spec it ran.
	events, err := k.Events()
	if err != nil {
		return plan, err
	}
	for _, event := range events {
		if event.Type == RunStartedEvent && event.ProcessID == plan.Roots[0] {
			plan.Started = event
		}
	}
	if plan.Started.ID == "" {
		return plan, fmt.Errorf("%w: root %s has no %s event", ErrNoRun, plan.Roots[0], RunStartedEvent)
	}
	if plan.Settings, err = ParseRunStarted(plan.Started.Data); err != nil {
		return plan, fmt.Errorf("%w: %v", ErrRunChanged, err)
	}
	plan.SpecID, plan.SpecSHA = plan.Started.Data["run_spec"], plan.Started.Data["run_spec_sha256"]
	if plan.SpecID == "" {
		return plan, fmt.Errorf("%w: %s names no run_spec", ErrNoRun, RunStartedEvent)
	}
	if err := store.ReadJSON(plan.SpecID, &plan.Recorded); err != nil {
		return plan, fmt.Errorf("read the recorded spec %s: %w", plan.SpecID, err)
	}
	if differs, err := specDifference(plan.Recorded.Spec, spec); err != nil {
		return plan, err
	} else if differs != "" {
		return plan, fmt.Errorf("%w: workflow %s differs from the spec the run started with (%s): %s", ErrRunChanged, spec.Name, plan.SpecID, differs)
	}

	// The entry agent's chain tip, recoverable.
	for _, process := range processes {
		if inRun[process.PID] && slices.Contains(plan.Roots, process.ParentPID) && process.Metadata["agent_id"] == spec.EntryAgent &&
			process.SupersededBy == "" && pidNumber(process.PID) > pidNumber(plan.Entry.PID) {
			plan.Entry = process
		}
	}
	entry := plan.Entry
	switch {
	case entry.PID == "":
		return plan, fmt.Errorf("%w: entry agent %s never started; start the run again", ErrNotContinuable, spec.EntryAgent)
	case entry.ExitStatus == nil:
		return plan, fmt.Errorf("%w: entry agent %s (%s) has no exit record", ErrNotReaped, spec.EntryAgent, entry.PID)
	case entry.ChainEnded():
		return plan, fmt.Errorf("%w: entry agent %s (%s) has ended (exit %d: %s); there is nothing of it to continue, and aos inspect shows what the run did", ErrNotContinuable, spec.EntryAgent, entry.PID, entry.ExitStatus.Code, entry.ExitStatus.Reason)
	case !entry.ExitStatus.Retryable:
		return plan, fmt.Errorf("%w: entry agent %s (%s) exited for good (exit %d: %s)", ErrNotContinuable, spec.EntryAgent, entry.PID, entry.ExitStatus.Code, entry.ExitStatus.Reason)
	case entry.ExitStatus.Checkpoint == "":
		return plan, fmt.Errorf("%w: entry agent %s (%s) has no checkpoint to continue from (it took no step); start the run again", ErrNotContinuable, spec.EntryAgent, entry.PID)
	}

	// What the run used.
	if plan.Used, err = runUsage(store, events, processes, inRun, plan); err != nil {
		return plan, err
	}
	if plan.Attempts, err = assignmentAttempts(store); err != nil {
		return plan, err
	}
	return plan, nil
}

// Recover continues the run plan found (PlanRecovery) with spec: the
// engine must be set up as for the run (its stores, tools and backend),
// with the budget, compaction and retry policies plan.Settings recorded.
// It refuses, changing nothing, a spec the engine would not start, a build
// that records a run differently from the one the run started under, and a
// run whose budget is spent; a refusal returns a summary with no RootPID.
// Otherwise the summary and error are Run's.
func (e *Engine) Recover(ctx context.Context, spec WorkflowSpec, plan RecoveryPlan) (RunSummary, error) {
	req := plan.Recorded.Request
	policy, unconfinable, err := e.prepare(ctx, spec, req)
	if err != nil {
		return RunSummary{}, err
	}
	if differs := e.recordDifference(spec, plan); differs != "" {
		return RunSummary{}, fmt.Errorf("%w: this build records a run differently from the one %s started under: %s", ErrRunChanged, plan.Started.ID, differs)
	}
	agent, _ := spec.Agent(spec.EntryAgent)

	// The run's account and step pool, with what it used.
	runAccount := runtime.NewAccount("run", e.Budget, runtime.Usage{Tokens: plan.Used.Tokens, Seconds: plan.Used.Seconds, GPUSeconds: plan.Used.GPUSeconds}, runtime.AccountFrom(ctx))
	runAccount.SetClock(e.Clock)
	ctx = runtime.WithAccount(ctx, runAccount)
	var pool *runtime.StepPool
	if spec.MaxRunSteps > 0 {
		pool = runtime.NewStepPool(spec.MaxRunSteps, plan.Used.Steps)
		ctx = runtime.WithStepPool(ctx, pool)
	}
	checker := &runtime.AgentRuntime{Kernel: e.Kernel, Artifacts: e.Artifacts, Clock: e.Clock}
	spent, err := checker.SpentBudget(ctx, plan.Entry.PID, plan.Entry.ExitStatus.Checkpoint, maxSteps(agent))
	if err != nil {
		return RunSummary{}, err
	}
	if spent != "" {
		return RunSummary{}, fmt.Errorf("%w: %s; recovering would only stop again", ErrNotContinuable, spent)
	}

	// From here the state directory changes: the new root first.
	k := e.Kernel
	e.Artifacts.BindProducers(func(pid string) error {
		_, err := k.Get(pid)
		return err
	})
	metadata := maps.Clone(plan.Root.Metadata)
	if metadata == nil {
		metadata = map[string]string{}
	}
	metadata["resumed_from"] = plan.Root.PID
	root, err := e.Kernel.Supersede(plan.Root.PID, kernel.ProcessSpec{Role: plan.Root.Role, Metadata: metadata}, map[string]string{"recovered_by": "aos recover"})
	if err != nil {
		// Another recover took it between the plan and now.
		return RunSummary{}, fmt.Errorf("%w: %v", ErrNotContinuable, err)
	}
	// Any error from here on is the run's: the new root exits with it.
	if _, err := e.Kernel.Transition(root.PID, kernel.StateRunning); err != nil {
		return e.finish(ctx, spec, req, policy, root.PID, AgentRun{}, err)
	}
	data := map[string]string{
		"predecessor":      plan.Root.PID,
		"roots":            strings.Join(plan.Roots, ","),
		"run_started":      plan.Started.ID,
		"run_spec":         plan.SpecID,
		"run_spec_sha256":  plan.SpecSHA,
		"entry_agent":      agent.ID,
		"entry_pid":        plan.Entry.PID,
		"entry_checkpoint": plan.Entry.ExitStatus.Checkpoint,
		"used_steps":       strconv.Itoa(plan.Used.Steps),
		"used_tokens":      strconv.Itoa(plan.Used.Tokens),
		"used_seconds":     strconv.FormatFloat(plan.Used.Seconds, 'f', 3, 64),
	}
	for name, value := range e.RunRecord {
		if _, own := data[name]; !own {
			data[name] = value
		}
	}
	recovered, err := e.Kernel.RecordEvent(root.PID, RunRecoveredEvent, data)
	if err != nil {
		return e.finish(ctx, spec, req, policy, root.PID, AgentRun{}, err)
	}
	e.emitKernelTrace("", root.PID, RecoveredTrace, fmt.Sprintf("run=%s of=%s entry=%s checkpoint=%s used_steps=%d used_tokens=%d used_seconds=%.0f",
		plan.Started.ID, plan.Root.PID, plan.Entry.PID, plan.Entry.ExitStatus.Checkpoint, plan.Used.Steps, plan.Used.Tokens, plan.Used.Seconds), recovered.ID)
	// The same run: model calls go on under its run.started.
	ctx = runtime.WithRunID(ctx, plan.Started.ID)
	for _, line := range unconfinable {
		e.emitTrace("", root.PID, RunUnconfinableTrace, line)
	}
	runAccount.Start()
	defer runAccount.Stop()
	e.pool = nil
	if spec.MaxParallel > 0 {
		e.pool = newAsyncPool()
	}
	e.workers = nil
	if spec.Workers != nil || spec.Integration != nil {
		e.workers = &workerState{attempts: maps.Clone(plan.Attempts)}
	}

	predecessor := plan.Entry
	run, err := e.drive(spec, req, agent, predecessor, root.PID, false, func(agentRuntime *runtime.AgentRuntime, options runtime.RunOptions) (runtime.RunResult, error) {
		options.RecoverParent = root.PID
		track := options.OnRecovered
		options.OnRecovered = func(successor kernel.Process) {
			track(successor)
			e.emitKernelTrace(agent.ID, successor.PID, RecoveredTrace, fmt.Sprintf("of=%s checkpoint=%s reason=%s", predecessor.PID, predecessor.ExitStatus.Checkpoint, predecessor.ExitStatus.Reason), successor.LastEventID)
		}
		return agentRuntime.Recover(ctx, predecessor.PID, "", nil, options)
	})
	run, err = e.supervise(ctx, spec, req, agent, root.PID, false, run, err)
	return e.finish(ctx, spec, req, policy, root.PID, run, err)
}

// recordDifference names the run.started fields of the engine's own whose
// values this engine would record differently for spec: a contract, a
// rule or a setting that changed since the run started. It is empty when
// there is none. The build and backend (RunRecord) may differ; run.recovered
// records the ones that continue the run.
func (e *Engine) recordDifference(spec WorkflowSpec, plan RecoveryPlan) string {
	own := *e
	own.RunRecord = nil
	now := own.runStartedData(spec, plan.SpecID, plan.SpecSHA)
	// The engine's own fields: those it records now, and those a default
	// engine records, which a run may have that this engine leaves out.
	names := maps.Clone(now)
	maps.Copy(names, (&Engine{Budget: e.Budget, Fault: e.Fault}).runStartedData(spec, plan.SpecID, plan.SpecSHA))
	var differs []string
	for _, name := range slices.Sorted(maps.Keys(names)) {
		recorded, had := plan.Started.Data[name]
		value, has := now[name]
		switch {
		case had && !has:
			differs = append(differs, fmt.Sprintf("%s none (the run has %s)", name, recorded))
		case has && !had:
			differs = append(differs, fmt.Sprintf("%s=%s (the run has none)", name, value))
		case has && recorded != value:
			differs = append(differs, fmt.Sprintf("%s=%s (the run has %s)", name, value, recorded))
		}
	}
	return strings.Join(differs, ", ")
}

// specDifference names what differs between the recorded spec and spec,
// by top-level field and, for agents, by agent; empty when they are the
// same.
func specDifference(recorded, spec WorkflowSpec) (string, error) {
	a, err := fieldsOf(recorded)
	if err != nil {
		return "", err
	}
	b, err := fieldsOf(spec)
	if err != nil {
		return "", err
	}
	names := map[string]bool{}
	for name := range a {
		names[name] = true
	}
	for name := range b {
		names[name] = true
	}
	var differs []string
	for _, name := range slices.Sorted(maps.Keys(names)) {
		if bytes.Equal(a[name], b[name]) {
			continue
		}
		if name == "agents" {
			differs = append(differs, agentDifference(recorded.Agents, spec.Agents)...)
			continue
		}
		differs = append(differs, name)
	}
	return strings.Join(differs, ", "), nil
}

func agentDifference(recorded, now []AgentSpec) []string {
	index := func(agents []AgentSpec) map[string][]byte {
		out := map[string][]byte{}
		for _, agent := range agents {
			out[agent.ID], _ = json.Marshal(agent)
		}
		return out
	}
	a, b := index(recorded), index(now)
	var differs []string
	for _, agent := range recorded {
		if other, ok := b[agent.ID]; !ok {
			differs = append(differs, "agent "+agent.ID+" (removed)")
		} else if !bytes.Equal(a[agent.ID], other) {
			differs = append(differs, "agent "+agent.ID)
		}
	}
	for _, agent := range now {
		if _, ok := a[agent.ID]; !ok {
			differs = append(differs, "agent "+agent.ID+" (added)")
		}
	}
	if len(differs) == 0 {
		differs = append(differs, "agents (order)")
	}
	return differs
}

func fieldsOf(spec WorkflowSpec) (map[string]json.RawMessage, error) {
	raw, err := json.Marshal(spec)
	if err != nil {
		return nil, err
	}
	var fields map[string]json.RawMessage
	err = json.Unmarshal(raw, &fields)
	return fields, err
}

// runProcesses are the processes under the run's roots, the roots too.
func runProcesses(processes []kernel.Process, roots []string) map[string]bool {
	in := map[string]bool{}
	for _, pid := range roots {
		in[pid] = true
	}
	for grew := true; grew; {
		grew = false
		for _, process := range processes {
			if !in[process.PID] && in[process.ParentPID] {
				in[process.PID], grew = true, true
			}
		}
	}
	return in
}

// runUsage is what the run consumed by the record. Steps: each process
// chain's latest checkpoint, summed over the chains (a successor's steps
// carry its predecessor's), as the run's step pool counts them. Tokens:
// the entry agent's latest checkpoint, which counts its delegates' (the
// model-call ledger may raise it: RaiseTokens). Seconds: the run's
// account runs from run.started, and from each run.recovered, to when its
// runner died: the reap's died_by, the dead runner's last heartbeat plus
// one interval (statedir.HeartbeatInterval), so a run command or a model
// call in flight at the kill counts up to it, though neither writes a
// record while it runs. It is never past the reap itself, nor before the
// last record; a reap without died_by (a runner from before heartbeats)
// counts to the last record, and what ran after it is lost.
func runUsage(store *artifact.Store, events []kernel.Event, processes []kernel.Process, inRun map[string]bool, plan RecoveryPlan) (runtime.Usage, error) {
	var used runtime.Usage
	usage, err := ProcessUsage(store)
	if err != nil {
		return used, err
	}
	for _, process := range processes {
		if inRun[process.PID] && process.SupersededBy == "" && strings.HasPrefix(process.Role, "agent:") {
			used.Steps += usage[process.PID].Steps
		}
	}
	entry := usage[plan.Entry.PID]
	used.Tokens = entry.Tokens

	roots := map[string]bool{}
	for _, pid := range plan.Roots {
		roots[pid] = true
	}
	var start, last time.Time
	open := false
	for _, event := range events {
		if !inRun[event.ProcessID] {
			continue
		}
		reaped := event.Type == "process.exited" && event.Data["reason"] == statedir.OrphanReason
		switch {
		case roots[event.ProcessID] && (event.Type == RunStartedEvent || event.Type == RunRecoveredEvent):
			start, last, open = event.Timestamp, event.Timestamp, true
		case open && reaped && roots[event.ProcessID]:
			end := last
			if diedBy, err := time.Parse(time.RFC3339Nano, event.Data["died_by"]); err == nil && diedBy.After(end) {
				end = diedBy
				if end.After(event.Timestamp) {
					end = event.Timestamp
				}
			}
			used.Seconds += end.Sub(start).Seconds()
			open = false
		case open && !reaped:
			last = event.Timestamp
		}
	}
	// Checkpoints are written after a step's events; the entry's own
	// account may know of more.
	used.Seconds = max(used.Seconds, entry.Seconds)
	// GPU seconds: the entry's checkpoint counts its delegates', and the
	// outcome records of the run's calls count a call after the last
	// checkpoint too. The larger wins; a budget never comes back.
	gpu, err := GPUSeconds(store)
	if err != nil {
		return used, err
	}
	var recorded float64
	for pid, seconds := range gpu {
		if inRun[pid] {
			recorded += seconds
		}
	}
	used.GPUSeconds = max(entry.GPUSeconds, recorded)
	return used, nil
}

// assignmentAttempts is each worker assignment's last attempt, from its
// assignment artifacts, so a new attempt goes on from it.
func assignmentAttempts(store *artifact.Store) (map[string]int, error) {
	records, err := store.List()
	if err != nil {
		return nil, err
	}
	attempts := map[string]int{}
	for _, record := range records {
		if record.Type != AssignmentArtifact {
			continue
		}
		if n, err := strconv.Atoi(record.Metadata["attempt"]); err == nil && n > attempts[record.Metadata["assignment"]] {
			attempts[record.Metadata["assignment"]] = n
		}
	}
	return attempts, nil
}

func pidNumber(pid string) int {
	n, _ := strconv.Atoi(strings.TrimPrefix(pid, "pid-"))
	return n
}

func plural(n int, one, many string) string {
	if n == 1 {
		return one
	}
	return many
}
