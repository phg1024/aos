package profile

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"sort"
	"strings"
	"time"
)

// Segment classes. A class names what a process was doing; the part before
// the dot is its group.
const (
	// ModelCall is a model call's wall time, request sent to reply read. A
	// streamed call's outcome records its first token (first_token_ms on
	// the span), which splits it into queue and prefill before, decode
	// after; older ledgers have no split.
	ModelCall = "model.call"
	// RuntimeTool is AOS's own time around a run call's command, where its
	// outcome records the run's timing: from the call to the command's
	// start (intent, arguments, confinement, mount snapshot) and from the
	// command's end to the outcome (stopping its group, listing changes,
	// the outcome record). Without the timing it is part of the tool.
	RuntimeTool = "runtime.tool"
	// ToolGPU is a trainrun tool call's time while the card held its run.
	ToolGPU = "tool.gpu"
	// ToolGPUUnmeasured is a trainrun tool call with no card record to split
	// it by: counted whole.
	ToolGPUUnmeasured = "tool.gpu_unmeasured"
	// ToolOther is every other tool call's time, and a trainrun call's time
	// off the card (start-up, teardown).
	ToolOther = "tool.other"
	// WaitChild is a delegator waiting on its delegates.
	WaitChild = "waiting.child"
	// WaitSleep is a sleep or poll command while the card was not busy.
	WaitSleep = "waiting.sleep"
	// WaitPollGPU is a sleep or poll command while the round's card was
	// busy: waiting on GPU work.
	WaitPollGPU = "waiting.poll_gpu"
	// WaitBlocked is a process parked (blocked or sleeping in the kernel).
	WaitBlocked = "waiting.blocked"
	// WaitBackoff is a backend retry's delay.
	WaitBackoff = "waiting.backoff"
	// WaitModelSlot is a model call's wait for a slot of the backend's
	// slot limiter, before it was sent: the time it queued behind other
	// calls at a server that serves fewer at once than were made. On the
	// critical path it is replaced by the call that held the slot.
	WaitModelSlot = "waiting.model_slot"
	// WaitAwait is an await_agents call: a delegator waiting on async
	// children it spawned earlier (Ch 16 G1). Unlike waiting.child, it can
	// be the wait an async child's exit ends, so the path can follow it.
	WaitAwait = "waiting.await"
	// RuntimeIntegrate and ToolVerify are the engine's integrate and verify
	// tools (Ch 16 G6): deterministic steps with no model call.
	RuntimeIntegrate = "runtime.integrate"
	ToolVerify       = "tool.verify"
	// Unaccounted is time no record explains.
	Unaccounted = "unaccounted"
	// RuntimePrefix starts the classes of runtime work: time up to the last
	// runtime record (checkpoint, memory, process, gate, verification ...)
	// in a gap between activities.
	RuntimePrefix = "runtime."
	// StepPrefix starts the classes of artifact-only rounds, whose records
	// bound each step (model call, tool and runtime together) but not its
	// parts: step.trainrun, step.sleep, step.other.
	StepPrefix = "step."
)

// Activity is one thing a process did, as its records bound it.
type Activity struct {
	Class  string
	Name   string
	Detail string
	// Kind is "trainrun" or "sleep" for run calls that are one.
	Kind     string
	Start    time.Time
	End      time.Time
	Children []string
	Args     map[string]any
	// Failed marks a tool call whose outcome was a tool_error.
	Failed bool
}

// Mark is a runtime record at one instant: a checkpoint, a memory write, a
// process event, a gate check. Kind backoff carries a retry's delay.
type Mark struct {
	Time  time.Time
	Kind  string
	Delay time.Duration
}

// Process is one kernel process of the round.
type Process struct {
	PID      string
	Parent   string
	AgentID  string
	Role     string
	Start    time.Time
	End      time.Time
	Exited   bool
	ExitCode int
	// Activities are disjoint and in time order once Build returns.
	Activities []Activity
	Marks      []Mark
	ModelCalls int
	ToolCalls  int
	Steps      int
	// ExtraCalls counts the calls beyond a step's first, by reason (retry,
	// resend, repair; "unrecorded" on a ledger that says none).
	ExtraCalls map[string]int
}

// Label names a process for people: its agent and pid.
func (p *Process) Label() string {
	name := p.AgentID
	if name == "" {
		name = strings.TrimPrefix(p.Role, "agent:")
	}
	if name == "" {
		name = "process"
	}
	return name + " (" + p.PID + ")"
}

// Delegation is an edge of the round's DAG: Parent waited from Start to End
// on Children (the delegate, and any predecessor a recovery replaced).
type Delegation struct {
	Parent   string    `json:"parent"`
	Children []string  `json:"children"`
	Agent    string    `json:"agent,omitempty"`
	Start    time.Time `json:"start"`
	End      time.Time `json:"end"`
	// Implicit is a child no delegate record names (a workflow's entry
	// agent): its window is its life.
	Implicit bool `json:"implicit,omitempty"`
	// Via is the action that started it: "delegate" or "spawn_agent".
	Via string `json:"via,omitempty"`
	// Pairing says how parent and child were paired: by a record naming
	// the child's pid, or by agent name and order.
	Pairing string `json:"pairing,omitempty"`
	// StartEvent is the kernel event that started the child's run (its
	// spawn, or a parked child's resume), where the delegate_result trace
	// names it; its process is always among Children.
	StartEvent string `json:"start_event,omitempty"`
	// Async is a spawn_agent call that returned while its child still ran.
	// Start and End are the call's; the child is on the path only through
	// a later wait of the parent's that its exit ends (JoinedAt).
	Async    bool      `json:"async,omitempty"`
	JoinedAt time.Time `json:"joined_at,omitzero"`
}

// Pairings.
const (
	PairDelegateResult = "delegate_result names the pid"
	PairSpawnResult    = "spawn_agent result names the pid"
	PairSpawnRecord    = "process.spawned names the parent, inside the call"
	PairAgentOrder     = "agent name and order"
)

// Interval is a stretch of time.
type Interval struct {
	Start time.Time
	End   time.Time
}

// Seconds is its length.
func (i Interval) Seconds() float64 { return i.End.Sub(i.Start).Seconds() }

// Card is what the round's records say about its GPU.
type Card struct {
	// Busy are the stretches the card held one of the round's trainrun runs.
	Busy []Interval
	// BusySource says where Busy came from: "budget" (trainrun's budget
	// records, second resolution), "exit" (exit.json seconds, aligned to the
	// end of the run's tool call), or "" (none).
	BusySource string
	Watch      *CardWatch
	Exits      []TrainrunExit
}

// Round is one round's records, normalized.
type Round struct {
	// Source is "records" (kernel log, trace and calls) or "artifacts"
	// (the artifact index alone: steps, unsplit).
	Source      string
	Start       time.Time
	End         time.Time
	Root        string
	Processes   map[string]*Process
	Order       []string
	Delegations []Delegation
	Card        Card
	Missing     []string
	Notes       []string

	timelines map[string][]Segment
	// runIntents are each process's run intents (tool.started), and
	// intentKind what the run call's whole command was, from its outcome's
	// payload: the trace keeps only 117 characters of it.
	runIntents map[string][]KernelEvent
	intentKind map[string]string
	// runTiming is each run intent's timing, from its outcome's payload,
	// and eventProcess each kernel event's process.
	runTiming    map[string]*RunTiming
	eventProcess map[string]string
	// cacheMarks are, per process, what can cost a model call its cached
	// prefix (addCacheMarks).
	cacheMarks map[string][]cacheMark
	// callPID is each model call's process, by its start line's seq; the
	// critical path follows a slot wait to the call it waited behind.
	callPID map[int]string
	// slotCalls are the calls a slot limiter admitted, in ledger order.
	slotCalls []slotCall
}

// slotCall is one call a slot limiter admitted: its wait and, once it
// returned, its service and the server's own compute time.
type slotCall struct {
	pid      string
	queued   time.Duration
	finished bool
	latency  time.Duration
	compute  *ServerTimings
}

// Wall is the round's wall time in seconds.
func (r *Round) Wall() float64 { return r.End.Sub(r.Start).Seconds() }

var (
	trainrunRE = regexp.MustCompile(`trainrun(\.py)?\b`)
	sleepRE    = regexp.MustCompile(`(^|[^A-Za-z0-9_.])sleep\s+[0-9]|time\.sleep\(|\bwatch\s+-n`)
	childPIDRE = regexp.MustCompile(`\bpid=(\S+)`)
	fromRE     = regexp.MustCompile(`\bfrom=(\S+)`)
	toRE       = regexp.MustCompile(`^to=(\S+)`)
)

// runKind says whether a run command is a trainrun run or a sleep/poll.
func runKind(command string) string {
	switch {
	case trainrunRE.MatchString(command):
		return "trainrun"
	case sleepRE.MatchString(command):
		return "sleep"
	}
	return ""
}

// Build turns a round's records into a Round.
func Build(rec *Records) (*Round, error) {
	r := &Round{Processes: map[string]*Process{}, Missing: rec.Missing, Notes: append([]string(nil), rec.Notes...)}
	switch {
	case len(rec.Events) > 0:
		r.Source = "records"
		if err := r.buildFromRecords(rec); err != nil {
			return nil, err
		}
		r.addCacheMarks(rec)
	case len(rec.Artifacts) > 0:
		r.Source = "artifacts"
		r.buildFromArtifacts(rec)
		r.Notes = append(r.Notes, "artifact-only round: each step (model call, tool and runtime together) is one segment, classed by its tool; the kernel log, trace and model-call ledger would split it")
	default:
		return nil, fmt.Errorf("profile: %s has no kernel log and no artifact index", rec.Inputs.StateDir)
	}
	if len(r.Processes) == 0 {
		return nil, fmt.Errorf("profile: no processes in %s", rec.Inputs.StateDir)
	}
	r.addMarks(rec)
	r.buildCard(rec)
	r.finish()
	r.resolveJoins()
	return r, nil
}

func (r *Round) process(pid string) *Process {
	p, ok := r.Processes[pid]
	if !ok {
		p = &Process{PID: pid}
		r.Processes[pid] = p
	}
	return p
}

func (r *Round) buildFromRecords(rec *Records) error {
	// Processes and their states, from the kernel log.
	type state struct {
		at    time.Time
		state string
	}
	states := map[string][]state{}
	latest := time.Time{}
	// run.recovered: aos recover put a new root in place of a reaped one.
	type recovery struct {
		id, root, predecessor string
		at                    time.Time
	}
	var recoveries []recovery
	for _, event := range rec.Events {
		if event.Timestamp.After(latest) {
			latest = event.Timestamp
		}
		switch event.Type {
		case "run.recovered":
			recoveries = append(recoveries, recovery{event.ID, event.ProcessID, event.Data["predecessor"], event.Timestamp})
		case "process.spawned":
			var spawned struct {
				PID       string            `json:"pid"`
				ParentPID string            `json:"parent_pid"`
				Role      string            `json:"role"`
				Metadata  map[string]string `json:"metadata"`
			}
			if err := json.Unmarshal([]byte(event.Data["process"]), &spawned); err != nil || spawned.PID == "" {
				spawned.PID = event.ProcessID
			}
			p := r.process(spawned.PID)
			p.Parent, p.Role, p.Start = spawned.ParentPID, spawned.Role, event.Timestamp
			p.AgentID = spawned.Metadata["agent_id"]
		case "process.transition":
			states[event.ProcessID] = append(states[event.ProcessID], state{event.Timestamp, event.Data["state"]})
		case "process.exited":
			p := r.process(event.ProcessID)
			p.End, p.Exited = event.Timestamp, true
			fmt.Sscanf(event.Data["code"], "%d", &p.ExitCode)
			states[event.ProcessID] = append(states[event.ProcessID], state{event.Timestamp, "exited"})
		}
	}
	for _, t := range rec.Trace {
		if t.Time.After(latest) {
			latest = t.Time
		}
	}
	for _, c := range rec.Calls {
		if c.Time.After(latest) {
			latest = c.Time
		}
	}
	// A recovered run's roots are one chain: each new root goes under the
	// one it replaced, and the round ends with the last.
	last := ""
	for _, rc := range recoveries {
		if p, ok := r.Processes[rc.root]; ok && rc.predecessor != "" {
			p.Parent = rc.predecessor
			last = rc.root
		}
		r.Notes = append(r.Notes, fmt.Sprintf("continued by aos recover (%s): root %s after %s at %s; the run did nothing between its runner's death and then", rc.id, rc.root, rc.predecessor, rc.at.Format(time.RFC3339)))
	}
	r.pickRoot()
	root := r.Processes[r.Root]
	r.Start = root.Start
	r.End = root.End
	ending := root
	if last != "" {
		ending = r.Processes[last]
		r.End = ending.End
	}
	if !ending.Exited {
		r.End = latest
		r.Notes = append(r.Notes, "the root process has no exit record: the round ends at its last record")
	}
	for _, pid := range sortedPIDs(r.Processes) {
		p := r.Processes[pid]
		if p.Start.IsZero() {
			p.Start = r.Start
			r.Notes = append(r.Notes, pid+" has no spawn record: it starts with the round")
		}
		if !p.Exited {
			p.End = r.End
			if pid != r.Root {
				r.Notes = append(r.Notes, pid+" has no exit record: it ends with the round")
			}
		}
	}

	// Parked stretches: blocked or sleeping until the next state.
	for pid, list := range states {
		p, ok := r.Processes[pid]
		if !ok {
			continue
		}
		for i, s := range list {
			if s.state != "blocked" && s.state != "sleeping" {
				continue
			}
			end := p.End
			if i+1 < len(list) {
				end = list[i+1].at
			}
			p.Activities = append(p.Activities, Activity{Class: WaitBlocked, Name: s.state, Start: s.at, End: end})
		}
	}

	r.runIntents, r.intentKind, r.runTiming, r.eventProcess = map[string][]KernelEvent{}, map[string]string{}, map[string]*RunTiming{}, map[string]string{}
	for _, event := range rec.Events {
		r.eventProcess[event.ID] = event.ProcessID
		if event.Type == "tool.started" && event.Data["tool"] == "run" {
			r.runIntents[event.ProcessID] = append(r.runIntents[event.ProcessID], event)
			r.intentKind[event.ID] = runKind(event.Data["target"])
		}
	}
	for _, a := range rec.Artifacts {
		info, ok := rec.Payloads[a.ID]
		if !ok || a.Metadata["intent"] == "" || a.Metadata["tool"] != "run" {
			continue
		}
		// An error or a cancel names no command: the intent's target stands.
		if info.Command != "" {
			r.intentKind[a.Metadata["intent"]] = info.Kind
		}
		if info.Timing != nil {
			r.runTiming[a.Metadata["intent"]] = info.Timing
		}
	}
	r.addModelCalls(rec)
	if len(rec.Trace) > 0 {
		r.addTraceActivities(rec)
	} else {
		r.addIntentTools(rec)
	}
	r.foldSpawns(rec)
	r.addImplicitChildren()
	return nil
}

// pickRoot is the earliest process with no parent in the round.
func (r *Round) pickRoot() {
	var roots []*Process
	for _, p := range r.Processes {
		if _, ok := r.Processes[p.Parent]; p.Parent == "" || !ok {
			roots = append(roots, p)
		}
	}
	sort.Slice(roots, func(i, j int) bool {
		if !roots[i].Start.Equal(roots[j].Start) {
			return roots[i].Start.Before(roots[j].Start)
		}
		return roots[i].PID < roots[j].PID
	})
	r.Root = roots[0].PID
	for _, other := range roots[1:] {
		r.Notes = append(r.Notes, fmt.Sprintf("%s has no parent in the round; it is counted under %s", other.PID, r.Root))
		other.Parent = r.Root
	}
}

// addModelCalls pairs each start with its outcome. A start no outcome
// names was in flight when its process ended.
func (r *Round) addModelCalls(rec *Records) {
	starts := map[int]CallRecord{}
	closed := map[int]bool{}
	r.callPID = map[int]string{}
	slotIndex := map[int]int{}
	for _, c := range rec.Calls {
		if c.Phase == "start" {
			starts[c.Seq] = c
			r.callPID[c.Seq] = c.PID
			if c.QueuedMS != nil {
				slotIndex[c.Seq] = len(r.slotCalls)
				r.slotCalls = append(r.slotCalls, slotCall{pid: c.PID, queued: time.Duration(*c.QueuedMS) * time.Millisecond})
			}
		}
	}
	for _, c := range rec.Calls {
		if c.Phase != "start" || c.QueuedMS == nil || *c.QueuedMS <= 0 {
			continue
		}
		p, ok := r.Processes[c.PID]
		if !ok {
			continue
		}
		queued := time.Duration(*c.QueuedMS) * time.Millisecond
		args := map[string]any{"queued_ms": *c.QueuedMS, "step": c.Step}
		if c.QueuedBehind > 0 {
			args["queued_behind"] = c.QueuedBehind
		}
		p.Activities = append(p.Activities, Activity{Class: WaitModelSlot, Name: c.Model, Start: c.Time.Add(-queued), End: c.Time, Args: args})
	}
	add := func(pid string, a Activity) {
		p, ok := r.Processes[pid]
		if !ok {
			r.Notes = append(r.Notes, "a model call names "+pid+", which is not in the kernel log")
			return
		}
		p.Activities = append(p.Activities, a)
		p.ModelCalls++
	}
	// Calls beyond a step's first, by reason. A start whose step already
	// had a call is one; the ledger says why, or (before it did) only
	// whether it was a repair.
	firstOfStep := map[string]bool{}
	for _, c := range rec.Calls {
		if c.Phase != "start" || c.Step == 0 {
			continue
		}
		key := fmt.Sprintf("%s/%d", c.PID, c.Step)
		if !firstOfStep[key] {
			firstOfStep[key] = true
			continue
		}
		p, ok := r.Processes[c.PID]
		if !ok {
			continue
		}
		if p.ExtraCalls == nil {
			p.ExtraCalls = map[string]int{}
		}
		p.ExtraCalls[callReason(c)]++
	}
	for _, c := range rec.Calls {
		args := map[string]any{"prompt_tokens": c.PromptTokens, "cached_tokens": c.CachedTokens, "completion_tokens": c.CompletionTokens, "latency_ms": c.LatencyMS, "step": c.Step}
		if c.Error != "" {
			args["error"] = true
		}
		if reason := callReason(c); reason != "unrecorded" {
			args["reason"] = reason
		}
		if c.FirstTokenMS != nil {
			args["first_token_ms"] = *c.FirstTokenMS
		}
		if len(c.ServerTiming) > 0 {
			args["server_timing"] = c.ServerTiming
		}
		if c.Phase != "start" {
			reasoningArgs(args, c)
		}
		switch c.Phase {
		case "outcome":
			start, ok := starts[c.Start]
			if !ok {
				r.Notes = append(r.Notes, fmt.Sprintf("model-call outcome %d names no start", c.Seq))
				continue
			}
			closed[c.Start] = true
			if setting := reasoningSetting(start); setting != "" {
				args["reasoning_setting"] = setting
			}
			if start.QueuedMS != nil {
				args["queued_ms"] = *start.QueuedMS
			}
			if c.Attempts > 1 {
				args["attempts"] = c.Attempts
			}
			if c.Timings != nil {
				args["server_prompt_ms"] = c.Timings.PromptMS
				args["server_predicted_ms"] = c.Timings.PredictedMS
			}
			if i, ok := slotIndex[c.Start]; ok {
				sc := &r.slotCalls[i]
				sc.finished, sc.latency, sc.compute = true, time.Duration(c.LatencyMS)*time.Millisecond, c.Timings
			}
			add(c.PID, Activity{Class: ModelCall, Name: c.Model, Start: start.Time, End: c.Time, Args: args})
		case "start":
		default:
			// A one-line record from before calls had two: it was written
			// when the call returned.
			start := c.Time.Add(-time.Duration(c.LatencyMS) * time.Millisecond)
			add(c.PID, Activity{Class: ModelCall, Name: c.Model, Start: start, End: c.Time, Args: args})
		}
	}
	for _, seq := range sortedInts(starts) {
		if closed[seq] {
			continue
		}
		c := starts[seq]
		p, ok := r.Processes[c.PID]
		if !ok {
			continue
		}
		args := map[string]any{"in_flight": true, "step": c.Step}
		if setting := reasoningSetting(c); setting != "" {
			args["reasoning_setting"] = setting
		}
		add(c.PID, Activity{Class: ModelCall, Name: c.Model, Start: c.Time, End: p.End, Args: args})
		r.Notes = append(r.Notes, fmt.Sprintf("model call %d of %s was in flight when its process ended", seq, c.PID))
	}
}

// addTraceActivities pairs tool calls with their results and delegations
// with their results, per process, from the trace.
func (r *Round) addTraceActivities(rec *Records) {
	type open struct {
		at     time.Time
		name   string
		detail string
	}
	tools := map[string]*open{}
	delegates := map[string][]open{}
	for _, t := range rec.Trace {
		p, ok := r.Processes[t.PID]
		switch t.Kind {
		case "tool_call":
			if !ok {
				continue
			}
			if prev := tools[t.PID]; prev != nil {
				r.addTool(p, prev.name, prev.detail, prev.at, t.Time, "cut off by the next call", "")
			}
			name, _, _ := strings.Cut(t.Detail, " ")
			tools[t.PID] = &open{t.Time, name, t.Detail}
		case "tool_result", "tool_error":
			if !ok || tools[t.PID] == nil {
				continue
			}
			call := tools[t.PID]
			// Newer outcome traces name the call's intent; with older ones
			// it is found by time.
			r.addTool(p, call.name, call.detail, call.at, t.Time, "", t.KernelEvent)
			if t.Kind == "tool_error" && call.name == "spawn_agent" {
				// A refused spawn started no child (foldSpawns).
				p.Activities[len(p.Activities)-1].Failed = true
			}
			tools[t.PID] = nil
		case "delegate":
			agent := ""
			if m := toRE.FindStringSubmatch(t.Detail); m != nil {
				agent = m[1]
			}
			delegates[t.PID] = append(delegates[t.PID], open{at: t.Time, name: agent})
		case "delegate_result":
			if !ok {
				continue
			}
			child, agent := "", ""
			if m := childPIDRE.FindStringSubmatch(t.Detail); m != nil {
				child = m[1]
			}
			if m := fromRE.FindStringSubmatch(t.Detail); m != nil {
				agent = m[1]
			}
			pairing := PairDelegateResult
			start := time.Time{}
			list := delegates[t.PID]
			for i := len(list) - 1; i >= 0; i-- {
				if list[i].name == agent && !list[i].at.After(t.Time) {
					start = list[i].at
					delegates[t.PID] = append(list[:i:i], list[i+1:]...)
					break
				}
			}
			if start.IsZero() {
				if c, ok := r.Processes[child]; ok {
					start = c.Start
				} else {
					r.Notes = append(r.Notes, "a delegate result on "+t.PID+" has no delegate record")
					continue
				}
			}
			r.addDelegation(t.PID, child, agent, start, t.Time, pairing)
			if t.KernelEvent != "" {
				r.namesStart(t.PID, t.KernelEvent)
			}
		}
	}
	for pid, call := range tools {
		if call != nil {
			p := r.Processes[pid]
			r.addTool(p, call.name, call.detail, call.at, p.End, "no result: the process ended", "")
		}
	}
	for pid, list := range delegates {
		if len(list) > 0 {
			r.Notes = append(r.Notes, fmt.Sprintf("%s: %d delegate record(s) with no result", pid, len(list)))
		}
	}
}

// addIntentTools is the fallback with no trace: world tools from their
// tool.started intent to their outcome artifact.
func (r *Round) addIntentTools(rec *Records) {
	ends := map[string]ArtifactRecord{}
	for _, a := range rec.Artifacts {
		if id := a.Metadata["intent"]; id != "" {
			ends[id] = a
		}
	}
	for _, event := range rec.Events {
		if event.Type != "tool.started" {
			continue
		}
		p, ok := r.Processes[event.ProcessID]
		if !ok {
			continue
		}
		end, cutoff := p.End, "no outcome: the process ended"
		if outcome, ok := ends[event.ID]; ok {
			end, cutoff = outcome.CreatedAt, ""
		}
		name := event.Data["tool"]
		r.addTool(p, name, name+" command="+event.Data["target"], event.Timestamp, end, cutoff, event.ID)
	}
	r.Notes = append(r.Notes, "no trace: only world tools (with a tool.started intent) have spans; other tools' time is unaccounted")
}

// addTool adds a tool call's span. intent is the call's tool.started event
// where a record names it; a run call's intent is otherwise the one inside
// the span. A run whose outcome recorded its timing is split: its command
// keeps the tool's class, and AOS's time around it is runtime.tool.
func (r *Round) addTool(p *Process, name, detail string, start, end time.Time, note, intent string) {
	a := Activity{Class: ToolOther, Name: name, Detail: shorten(detail), Start: start, End: end}
	if note != "" {
		a.Args = map[string]any{"note": note}
	}
	p.ToolCalls++
	switch name {
	case "await_agents":
		a.Class = WaitAwait
	case "integrate":
		a.Class = RuntimeIntegrate
	case "verify":
		a.Class = ToolVerify
	}
	if name != "run" {
		p.Activities = append(p.Activities, a)
		return
	}
	a.Kind = runKind(detail)
	if intent == "" {
		for _, event := range r.runIntents[p.PID] {
			if !event.Timestamp.Before(start) && !event.Timestamp.After(end) {
				intent = event.ID
				break
			}
		}
	}
	if kind, ok := r.intentKind[intent]; ok && kind != "" {
		a.Kind = kind
	}
	timing := r.runTiming[intent]
	if timing == nil || note != "" {
		p.Activities = append(p.Activities, a)
		return
	}
	clamp := func(t time.Time) time.Time { return maxTime(start, minTime(end, t)) }
	execStart := clamp(timing.StartedAt.Add(time.Duration(timing.SetupMS) * time.Millisecond))
	execEnd := clamp(execStart.Add(time.Duration(timing.ExecMS) * time.Millisecond))
	if a.Args == nil {
		a.Args = map[string]any{}
	}
	a.Args["setup_ms"], a.Args["exec_ms"], a.Args["finish_ms"] = timing.SetupMS, timing.ExecMS, timing.FinishMS
	if execStart.After(start) {
		p.Activities = append(p.Activities, Activity{Class: RuntimeTool, Name: "run setup", Start: start, End: execStart})
	}
	a.Start, a.End = execStart, execEnd
	if execEnd.After(execStart) {
		p.Activities = append(p.Activities, a)
	}
	if end.After(execEnd) {
		p.Activities = append(p.Activities, Activity{Class: RuntimeTool, Name: "run finish", Start: execEnd, End: end})
	}
}

// namesStart records on parent's last delegation the event that started
// its child's run, and makes sure that event's process is a child.
func (r *Round) namesStart(parent, event string) {
	for i := len(r.Delegations) - 1; i >= 0; i-- {
		d := &r.Delegations[i]
		if d.Parent != parent {
			continue
		}
		d.StartEvent = event
		pid := r.eventProcess[event]
		if _, ok := r.Processes[pid]; !ok || slices.Contains(d.Children, pid) {
			return
		}
		d.Children = append([]string{pid}, d.Children...)
		p := r.Processes[parent]
		for j := len(p.Activities) - 1; j >= 0; j-- {
			if w := &p.Activities[j]; w.Class == WaitChild && w.Start.Equal(d.Start) {
				w.Children = d.Children
				break
			}
		}
		return
	}
}

// addDelegation records parent's wait on child, with any predecessor of the
// child under the same parent and agent that lived inside the window.
func (r *Round) addDelegation(parent, child, agent string, start, end time.Time, pairing string) {
	p, ok := r.Processes[parent]
	if !ok {
		return
	}
	children := []string{}
	if _, ok := r.Processes[child]; ok {
		children = append(children, child)
	}
	for _, pid := range sortedPIDs(r.Processes) {
		c := r.Processes[pid]
		if pid == child || c.Parent != parent || (agent != "" && c.AgentID != agent) {
			continue
		}
		if !c.Start.Before(start) && !c.Start.After(end) {
			children = append(children, pid)
		}
	}
	sort.Slice(children, func(i, j int) bool { return r.Processes[children[i]].Start.Before(r.Processes[children[j]].Start) })
	p.Activities = append(p.Activities, Activity{Class: WaitChild, Name: agent, Start: start, End: end, Children: children})
	r.Delegations = append(r.Delegations, Delegation{Parent: parent, Children: children, Agent: agent, Start: start, End: end, Via: "delegate", Pairing: pairing})
}

// addImplicitChildren gives every child no delegation names a window in its
// parent: its own life (a workflow root waits on its entry agent so).
func (r *Round) addImplicitChildren() {
	named := map[string]bool{}
	for _, d := range r.Delegations {
		for _, c := range d.Children {
			named[c] = true
		}
	}
	for _, pid := range sortedPIDs(r.Processes) {
		c := r.Processes[pid]
		if pid == r.Root || named[pid] {
			continue
		}
		p, ok := r.Processes[c.Parent]
		if !ok {
			continue
		}
		p.Activities = append(p.Activities, Activity{Class: WaitChild, Name: c.AgentID, Start: c.Start, End: c.End, Children: []string{pid}})
		r.Delegations = append(r.Delegations, Delegation{Parent: c.Parent, Children: []string{pid}, Agent: c.AgentID, Start: c.Start, End: c.End, Implicit: true})
	}
}

// buildFromArtifacts rebuilds a round from its artifact index alone: each
// process's checkpoints bound its steps, delegate results its waits.
func (r *Round) buildFromArtifacts(rec *Records) {
	byPID := map[string][]ArtifactRecord{}
	for _, a := range rec.Artifacts {
		byPID[a.ProducerPID] = append(byPID[a.ProducerPID], a)
		if a.Type == "run_spec" && r.Root == "" {
			r.Root = a.ProducerPID
		}
	}
	for pid, list := range byPID {
		p := r.process(pid)
		p.Start, p.End = list[0].CreatedAt, list[len(list)-1].CreatedAt
	}
	// Who ran under whom: agent_run and delegate_result payloads.
	for _, a := range rec.Artifacts {
		info, ok := rec.Payloads[a.ID]
		if !ok {
			continue
		}
		switch a.Type {
		case "agent_run":
			p := r.process(a.ProducerPID)
			if info.AgentID != "" {
				p.AgentID = info.AgentID
			}
			if info.ParentPID != "" {
				p.Parent = info.ParentPID
			}
			p.End, p.Exited = a.CreatedAt, true
		case "delegate_result":
			if c, ok := r.Processes[info.PID]; ok {
				c.Parent = a.ProducerPID
				if c.AgentID == "" {
					c.AgentID = info.AgentID
				}
			}
		}
	}
	if r.Root == "" {
		r.pickRoot()
	} else {
		for _, p := range r.Processes {
			if _, ok := r.Processes[p.Parent]; p.PID != r.Root && (p.Parent == "" || !ok) {
				p.Parent = r.Root
			}
		}
	}
	root := r.Processes[r.Root]
	r.Start, r.End = root.Start, root.End
	for _, p := range r.Processes {
		if p.End.After(r.End) {
			r.End = p.End
		}
	}
	root.End, root.Exited = r.End, true

	// A delegate's window opens at the delegator's last checkpoint before
	// the delegate's first record: the step that delegated. The delegate's
	// life is taken to start there (its spawn is not in the index).
	checkpoints := map[string][]time.Time{}
	for pid, list := range byPID {
		for _, a := range list {
			if a.Type == "checkpoint" {
				checkpoints[pid] = append(checkpoints[pid], a.CreatedAt)
			}
		}
	}
	for _, a := range rec.Artifacts {
		if a.Type != "delegate_result" {
			continue
		}
		info := rec.Payloads[a.ID]
		child := info.PID
		if child == "" {
			child = a.Metadata["pid"]
		}
		c, ok := r.Processes[child]
		if !ok {
			continue
		}
		start := r.Processes[a.ProducerPID].Start
		for _, t := range checkpoints[a.ProducerPID] {
			if t.After(c.Start) {
				break
			}
			start = t
		}
		c.Start = start
		r.addDelegation(a.ProducerPID, child, c.AgentID, start, a.CreatedAt, PairDelegateResult)
	}
	r.foldArtifactSpawns(rec, checkpoints)
	// The root's other children (its entry agent) start with the round.
	for _, p := range r.Processes {
		if p.Parent == r.Root {
			named := false
			for _, d := range r.Delegations {
				named = named || contains(d.Children, p.PID)
			}
			if !named {
				p.Start = root.Start
			}
		}
	}
	r.addImplicitChildren()

	// Steps: from one checkpoint (or the process's start) to the next, classed
	// by the step's tool; a step that holds a delegation window is the wait.
	tools := map[string][]ArtifactRecord{}
	for pid, list := range byPID {
		for _, a := range list {
			if a.Type == "tool_result" || a.Type == "tool_error" {
				tools[pid] = append(tools[pid], a)
			}
		}
	}
	for _, pid := range sortedPIDs(r.Processes) {
		if pid == r.Root {
			continue // the workflow root runs no steps
		}
		p := r.Processes[pid]
		prev := p.Start
		ends := append([]time.Time(nil), checkpoints[pid]...)
		if p.Exited && (len(ends) == 0 || p.End.After(ends[len(ends)-1])) {
			ends = append(ends, p.End)
		}
		for _, end := range ends {
			if !end.After(prev) {
				continue
			}
			if r.holdsDelegation(p, prev, end) {
				prev = end
				continue
			}
			name, kind := "exit", ""
			for _, t := range tools[pid] {
				if t.CreatedAt.After(prev) && !t.CreatedAt.After(end) {
					name = t.Metadata["tool"]
					kind = ""
					if name == "run" {
						kind = rec.Payloads[t.ID].Kind
					}
				}
			}
			class := StepPrefix + "other"
			if kind != "" {
				class = StepPrefix + kind
			}
			p.Activities = append(p.Activities, Activity{Class: class, Name: name, Kind: kind, Start: prev, End: end})
			p.Steps++
			prev = end
		}
	}
}

func (r *Round) holdsDelegation(p *Process, start, end time.Time) bool {
	for _, a := range p.Activities {
		if a.Class == WaitChild && !a.Start.Before(start) && a.Start.Before(end) {
			return true
		}
	}
	return false
}

// addMarks collects runtime records: kernel events (but tool intents),
// checkpoints and memory writes, gate checks.
func (r *Round) addMarks(rec *Records) {
	add := func(pid string, m Mark) {
		if p, ok := r.Processes[pid]; ok {
			p.Marks = append(p.Marks, m)
		}
	}
	for _, event := range rec.Events {
		if event.Type == "tool.started" {
			continue
		}
		m := Mark{Time: event.Timestamp, Kind: markKind(event.Type)}
		if event.Type == "backend.retry" {
			m.Delay, _ = time.ParseDuration(event.Data["delay"])
		}
		add(event.ProcessID, m)
	}
	for _, a := range rec.Artifacts {
		kind := ""
		switch a.Type {
		case "checkpoint":
			kind = "checkpoint"
		case "memory_segment", "working_memory":
			kind = "memory"
		case "verification":
			kind = "verification"
		case "agent_run", "delegate_result", "workflow_summary", "run_spec", "delegation_handles":
			kind = "record"
		default:
			continue
		}
		add(a.ProducerPID, Mark{Time: a.CreatedAt, Kind: kind})
	}
	for _, t := range rec.Trace {
		if t.Kind == "gate_check" {
			add(t.PID, Mark{Time: t.Time, Kind: "gate"})
		}
	}
	for _, p := range r.Processes {
		sort.SliceStable(p.Marks, func(i, j int) bool { return p.Marks[i].Time.Before(p.Marks[j].Time) })
	}
}

func markKind(eventType string) string {
	if eventType == "backend.retry" {
		return "backoff"
	}
	if eventType == "run.started" {
		return "process"
	}
	group, _, _ := strings.Cut(eventType, ".")
	switch group {
	case "process", "supervisor":
		return "process"
	case "memory", "verification", "ipc", "lease":
		return group
	}
	return "other"
}

// runtimeOrder ranks mark kinds for naming a runtime stretch.
var runtimeOrder = []string{"gate", "verification", "memory", "checkpoint", "process", "ipc", "lease", "record", "other"}

// buildCard places the round's GPU runs in time.
func (r *Round) buildCard(rec *Records) {
	r.Card.Watch = rec.CardWatch
	r.Card.Exits = rec.Exits
	for _, b := range rec.Budget {
		end, err := parseClock(b.Ended)
		if err != nil {
			r.Notes = append(r.Notes, fmt.Sprintf("budget record in %s: unreadable end time %q", b.File, b.Ended))
			continue
		}
		start := end.Add(-time.Duration(b.GPUSeconds * float64(time.Second)))
		r.Card.Busy = append(r.Card.Busy, Interval{start, end})
	}
	if len(r.Card.Busy) > 0 {
		r.Card.BusySource = "budget"
	} else if len(rec.Exits) > 0 {
		// No budget records: place each run at the end of the trainrun call
		// whose command names its run directory.
		for _, exit := range rec.Exits {
			if exit.Seconds <= 0 {
				continue
			}
			for _, p := range r.Processes {
				for _, a := range p.Activities {
					if a.Kind == "trainrun" && strings.Contains(a.Detail, "/"+exit.Run) {
						start := a.End.Add(-time.Duration(exit.Seconds * float64(time.Second)))
						if start.Before(a.Start) {
							start = a.Start
						}
						r.Card.Busy = append(r.Card.Busy, Interval{start, a.End})
					}
				}
			}
		}
		if len(r.Card.Busy) > 0 {
			r.Card.BusySource = "exit"
			r.Notes = append(r.Notes, "no budget records: card time is trainrun's exit.json seconds, placed at the end of each trainrun call")
		}
	}
	r.Card.Busy = union(r.Card.Busy)
}

// parseClock reads trainrun's and cardwatch's times (strftime %z, second
// resolution) and RFC 3339.
func parseClock(value string) (time.Time, error) {
	for _, layout := range []string{"2006-01-02T15:04:05-0700", time.RFC3339Nano} {
		if t, err := time.Parse(layout, value); err == nil {
			return t, nil
		}
	}
	return time.Time{}, fmt.Errorf("unreadable time %q", value)
}

// finish orders and trims each process's activities so they are disjoint
// and inside its life. Where two overlap, waits on children win, then
// parked waits, then tools, then model calls.
func (r *Round) finish() {
	rank := func(class string) int {
		switch {
		case class == WaitChild:
			return 0
		case class == WaitBlocked:
			return 1
		case strings.HasPrefix(class, "tool."):
			return 2
		case class == ModelCall:
			return 3
		}
		return 4
	}
	for _, pid := range sortedPIDs(r.Processes) {
		p := r.Processes[pid]
		if p.End.Before(p.Start) {
			p.End = p.Start
		}
		list := p.Activities
		sort.SliceStable(list, func(i, j int) bool {
			if !list[i].Start.Equal(list[j].Start) {
				return list[i].Start.Before(list[j].Start)
			}
			return rank(list[i].Class) < rank(list[j].Class)
		})
		var out []Activity
		trimmed := 0.0
		cursor := p.Start
		for _, a := range list {
			length := a.End.Sub(a.Start).Seconds()
			if a.Start.Before(cursor) {
				a.Start = cursor
			}
			if a.End.After(p.End) {
				a.End = p.End
			}
			if !a.End.After(a.Start) {
				trimmed += length
				continue
			}
			trimmed += length - a.End.Sub(a.Start).Seconds()
			out = append(out, a)
			cursor = a.End
		}
		if trimmed > 0.001 {
			r.Notes = append(r.Notes, fmt.Sprintf("%s: %.3f s of overlapping activity trimmed", pid, trimmed))
		}
		p.Activities = out
	}
	r.Order = r.Order[:0]
	var walk func(pid string, depth int)
	seen := map[string]bool{}
	walk = func(pid string, depth int) {
		if seen[pid] || depth > 64 {
			return
		}
		seen[pid] = true
		r.Order = append(r.Order, pid)
		var children []string
		for _, c := range sortedPIDs(r.Processes) {
			if r.Processes[c].Parent == pid && c != pid {
				children = append(children, c)
			}
		}
		for _, c := range children {
			walk(c, depth+1)
		}
	}
	walk(r.Root, 0)
	for _, pid := range sortedPIDs(r.Processes) {
		if !seen[pid] {
			r.Order = append(r.Order, pid)
		}
	}
	sort.SliceStable(r.Delegations, func(i, j int) bool { return r.Delegations[i].Start.Before(r.Delegations[j].Start) })
	r.timelines = map[string][]Segment{}
}

func sortedPIDs(m map[string]*Process) []string {
	out := make([]string, 0, len(m))
	for pid := range m {
		out = append(out, pid)
	}
	sort.Strings(out)
	return out
}

func sortedInts[V any](m map[int]V) []int {
	out := make([]int, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Ints(out)
	return out
}

func contains(list []string, value string) bool {
	for _, item := range list {
		if item == value {
			return true
		}
	}
	return false
}

// union merges intervals into disjoint ones in time order.
func union(list []Interval) []Interval {
	sort.Slice(list, func(i, j int) bool { return list[i].Start.Before(list[j].Start) })
	var out []Interval
	for _, i := range list {
		if !i.End.After(i.Start) {
			continue
		}
		if n := len(out); n > 0 && !i.Start.After(out[n-1].End) {
			if i.End.After(out[n-1].End) {
				out[n-1].End = i.End
			}
			continue
		}
		out = append(out, i)
	}
	return out
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

// callReason is the ledger's reason for a call (retry, resend, repair);
// "repair" where an older ledger marks only that, and "unrecorded" where
// it says nothing, as on every step's first call.
func callReason(c CallRecord) string {
	switch {
	case c.Reason != "":
		return c.Reason
	case c.Repair:
		return "repair"
	}
	return "unrecorded"
}
