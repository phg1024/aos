// Package profiletest writes small synthetic rounds for the profiler's
// tests, through the record types AOS itself writes (kernel.Event,
// agentflow.TraceRecord, inference.CallRecord, artifact.Artifact), so a
// change to those formats shows up here.
package profiletest

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/inference"
	"aos/internal/kernel"
	"aos/internal/runlog"
	"aos/internal/runtime"
)

// T0 is every synthetic round's start: a whole second, so trainrun's
// second-resolution budget times land exactly.
var T0 = time.Date(2026, 12, 6, 10, 0, 0, 0, time.UTC)

// At is T0 plus seconds.
func At(seconds float64) time.Time {
	return T0.Add(time.Duration(seconds * float64(time.Second)))
}

// Builder collects a round's records.
type Builder struct {
	Events    []kernel.Event
	Trace     []agentflow.TraceRecord
	Calls     []inference.CallRecord
	Artifacts map[string]artifact.Artifact
	Payloads  map[string][]byte
	agents    map[string]string
}

// New starts an empty round.
func New() *Builder {
	return &Builder{Artifacts: map[string]artifact.Artifact{}, Payloads: map[string][]byte{}, agents: map[string]string{}}
}

func (b *Builder) event(pid, kind string, at float64, data map[string]string) string {
	id := fmt.Sprintf("evt-%06d", len(b.Events)+1)
	b.Events = append(b.Events, kernel.Event{ID: id, ProcessID: pid, Type: kind, Timestamp: At(at), Data: data})
	return id
}

func (b *Builder) trace(pid, kind, detail string, at float64) {
	b.traceEvent(pid, kind, detail, at, "")
}

func (b *Builder) traceEvent(pid, kind, detail string, at float64, kernelEvent string) {
	b.Trace = append(b.Trace, agentflow.TraceRecord{Seq: len(b.Trace) + 1, Time: At(at), AgentID: b.agents[pid], PID: pid, Kind: kind, Detail: detail, KernelEvent: kernelEvent})
}

// SpawnEvent is the ID of pid's process.spawned event.
func (b *Builder) SpawnEvent(pid string) string {
	for _, e := range b.Events {
		if e.ProcessID == pid && e.Type == "process.spawned" {
			return e.ID
		}
	}
	return ""
}

// Spawn records a process's spawn and its move to running.
func (b *Builder) Spawn(pid, parent, agent string, at float64) {
	b.agents[pid] = agent
	role := "agent:" + agent
	if parent == "" {
		role = "workflow:synthetic"
	}
	process := kernel.Process{PID: pid, ParentPID: parent, Role: role, State: kernel.StateReady, Metadata: map[string]string{"agent_id": agent}, CreatedAt: At(at), UpdatedAt: At(at)}
	encoded, _ := json.Marshal(process)
	b.event(pid, "process.spawned", at, map[string]string{"process": string(encoded)})
	b.event(pid, "process.transition", at, map[string]string{"state": "running"})
	if parent != "" {
		b.trace(pid, "start", "goal", at)
	}
}

// Transition records a state change (blocked, sleeping, running).
func (b *Builder) Transition(pid, state string, at float64) {
	b.event(pid, "process.transition", at, map[string]string{"state": state})
}

// Exit records a process's exit.
func (b *Builder) Exit(pid string, at float64, code int) {
	b.event(pid, "process.exited", at, map[string]string{"code": fmt.Sprint(code), "reason": "done", "retryable": "false"})
	if b.agents[pid] != "" {
		b.trace(pid, "exit", fmt.Sprintf("code=%d reason=done retryable=false", code), at)
	}
}

// Model records a model call's start and outcome lines.
func (b *Builder) Model(pid string, from, to float64, prompt, completion int) {
	start := len(b.Calls) + 1
	b.Calls = append(b.Calls,
		inference.CallRecord{Seq: start, Phase: inference.PhaseStart, Time: At(from), PID: pid, AgentID: b.agents[pid], Backend: "synthetic", Model: "m", RequestSHA256: "x"},
		inference.CallRecord{Seq: start + 1, Phase: inference.PhaseOutcome, Start: start, Time: At(to), PID: pid, AgentID: b.agents[pid], Backend: "synthetic", Model: "m",
			PromptTokens: prompt, CompletionTokens: completion, LatencyMS: int64((to - from) * 1000), RequestSHA256: "x"})
}

// ModelTokens records a finished call of the given length with cached
// prompt tokens, for fits of latency on tokens.
func (b *Builder) ModelTokens(pid string, from, seconds float64, prompt, cached, completion int) {
	start := len(b.Calls) + 1
	b.Calls = append(b.Calls,
		inference.CallRecord{Seq: start, Phase: inference.PhaseStart, Time: At(from), PID: pid, AgentID: b.agents[pid], Backend: "synthetic", Model: "m", RequestSHA256: "x"},
		inference.CallRecord{Seq: start + 1, Phase: inference.PhaseOutcome, Start: start, Time: At(from + seconds), PID: pid, AgentID: b.agents[pid], Backend: "synthetic", Model: "m",
			PromptTokens: prompt, CachedTokens: cached, CompletionTokens: completion, LatencyMS: int64(math.Round(seconds * 1000)), RequestSHA256: "x"})
}

// FirstToken gives the last call's outcome a first token, ms after its
// start, and a server timing header, as a streamed call records them.
func (b *Builder) FirstToken(ms int64) {
	last := &b.Calls[len(b.Calls)-1]
	last.FirstTokenMS = &ms
	last.ServerTiming = map[string]string{"Server-Timing": "prefill;dur=1"}
}

// Reasoning gives the last call's outcome what it showed of its
// reasoning: the server's count (nil for none), the reasoning text kept
// apart, and the reply.
func (b *Builder) Reasoning(tokens *int, reasoning, response string) {
	last := &b.Calls[len(b.Calls)-1]
	last.ReasoningTokens, last.Reasoning, last.Response = tokens, reasoning, response
}

// Queued marks the last call as admitted by a slot limiter: its start line
// records the wait (ms) and the start seq of the call it waited behind (0
// for none), as the driver does. The start line's time stays the send.
func (b *Builder) Queued(ms int64, behind int) {
	last := b.Calls[len(b.Calls)-1]
	start := &b.Calls[last.Start-1]
	start.QueuedMS, start.QueuedBehind = &ms, behind
}

// ServerTimings gives the last call's outcome the server's compute timing.
func (b *Builder) ServerTimings(promptMS, predictedMS float64) {
	b.Calls[len(b.Calls)-1].Timings = &inference.ServerTimings{PromptMS: promptMS, PredictedMS: predictedMS}
}

// ReasoningSetting marks the last call as sent with its agent's reasoning
// setting ("off", "budget N"), on its start line as the driver records it.
func (b *Builder) ReasoningSetting(setting string) {
	last := b.Calls[len(b.Calls)-1]
	b.Calls[last.Start-1].ReasoningSetting = setting
}

// CallStep puts the last call in its process's step, as the runtime
// records it, with the reason the ledger gives for a call that is not its
// step's first ("" for none) and the older repair mark.
func (b *Builder) CallStep(step int, reason string, repair bool) {
	last := b.Calls[len(b.Calls)-1]
	for _, i := range []int{last.Start - 1, len(b.Calls) - 1} {
		b.Calls[i].Step, b.Calls[i].Reason, b.Calls[i].Repair = step, reason, repair
	}
}

// ModelError records a failed call; with retry > 0, the runtime's
// backend.retry event and its delay follow it.
func (b *Builder) ModelError(pid string, from, to float64, retry time.Duration) {
	start := len(b.Calls) + 1
	b.Calls = append(b.Calls,
		inference.CallRecord{Seq: start, Phase: inference.PhaseStart, Time: At(from), PID: pid, Backend: "synthetic", Model: "m", RequestSHA256: "x"},
		inference.CallRecord{Seq: start + 1, Phase: inference.PhaseOutcome, Start: start, Time: At(to), PID: pid, Backend: "synthetic", Model: "m", Error: "503", LatencyMS: int64((to - from) * 1000), RequestSHA256: "x"})
	if retry > 0 {
		b.event(pid, "backend.retry", to, map[string]string{"delay": retry.String()})
	}
}

// ModelStart records a call that never returned.
func (b *Builder) ModelStart(pid string, from float64) {
	b.Calls = append(b.Calls, inference.CallRecord{Seq: len(b.Calls) + 1, Phase: inference.PhaseStart, Time: At(from), PID: pid, Backend: "synthetic", Model: "m", RequestSHA256: "x"})
}

// Tool records a tool call and its result in the trace; a run call also
// gets its tool.started intent and an outcome artifact naming it. call is
// the trace's text: "read_file path=x", "run command=sleep 60".
//
// As AOS does, the trace keeps 117 characters of the command and the
// intent 200; the outcome's payload keeps it whole.
func (b *Builder) Tool(pid, call string, from, to float64) {
	name, rest, _ := strings.Cut(call, " ")
	command := strings.TrimPrefix(rest, "command=")
	traced := call
	if name == "run" && len(command) > 120 {
		traced = "run command=" + command[:117] + "..."
	}
	b.trace(pid, "tool_call", traced, from)
	metadata := map[string]string{"tool": name}
	if name == "run" {
		target := command
		if len(target) > 200 {
			target = target[:200] + "..."
		}
		id := b.event(pid, runtime.ToolStartedEvent, from, map[string]string{"tool": name, "target": target})
		metadata["intent"] = id
	}
	b.trace(pid, "tool_result", name+" ok", to)
	b.artifact(pid, "tool_result", to, metadata, map[string]any{"tool": name, "output": map[string]string{"command": command}})
}

// ToolOutput records a tool call whose result's payload is about bytes
// long, for the cache classes' large results.
func (b *Builder) ToolOutput(pid, name string, from, to float64, bytes int) {
	b.trace(pid, "tool_call", name+" path=x", from)
	b.trace(pid, "tool_result", name+" ok", to)
	b.artifact(pid, "tool_result", to, map[string]string{"tool": name}, map[string]any{"tool": name, "output": map[string]string{"content": strings.Repeat("x", bytes)}})
}

// TimedRun records a run call from from to to whose outcome records its
// timing: the command starts setup seconds after the call reached the
// tool (0.002 after from) and runs exec seconds; finish is the tool's own
// time after it. With failed, the outcome is a tool_error. With
// nameIntent, the outcome trace names the intent, as newer traces do.
func (b *Builder) TimedRun(pid, command string, from, to, setup, exec, finish float64, failed, nameIntent bool) {
	b.trace(pid, "tool_call", "run command="+command, from)
	id := b.event(pid, runtime.ToolStartedEvent, from+0.001, map[string]string{"tool": "run", "target": command})
	kernelEvent := ""
	if nameIntent {
		kernelEvent = id
	}
	timing := map[string]any{"started_at": At(from + 0.002), "setup_ms": int64(setup * 1000), "exec_ms": int64(exec * 1000), "finish_ms": int64(finish * 1000)}
	metadata := map[string]string{"tool": "run", "intent": id}
	if failed {
		b.traceEvent(pid, "tool_error", "run command="+command+" error=command execution timed out", to, kernelEvent)
		b.artifact(pid, "tool_error", to, metadata, map[string]any{"tool": "run", "error": "command execution timed out", "timing": timing})
		return
	}
	b.traceEvent(pid, "tool_result", "run ok", to, kernelEvent)
	b.artifact(pid, "tool_result", to, metadata, map[string]any{"tool": "run", "output": map[string]string{"command": command}, "timing": timing})
}

// DelegateResultStarted is DelegateResult whose trace names the event
// that started the child's run, as newer traces do.
func (b *Builder) DelegateResultStarted(parent, child, startEvent string, at float64) {
	b.traceEvent(parent, "delegate_result", fmt.Sprintf("from=%s pid=%s reason=done", b.agents[child], child), at, startEvent)
	b.artifact(parent, "delegate_result", at, map[string]string{"agent_id": b.agents[child], "pid": child}, map[string]any{"agent_id": b.agents[child], "pid": child})
}

// SpawnRefused records a spawn_agent call by parent from from to to that
// the runtime refused: its outcome is a tool_error, and it starts no child.
func (b *Builder) SpawnRefused(parent, agent string, from, to float64) {
	b.trace(parent, "tool_call", "spawn_agent agent_id="+agent+" goal=work", from)
	b.trace(parent, "tool_error", "spawn_agent error=refused", to)
	b.artifact(parent, "tool_error", to, map[string]string{"tool": "spawn_agent"}, map[string]any{"tool": "spawn_agent", "error": "refused"})
}

// SpawnAgent records a spawn_agent call by parent from from to to, for a
// child of agent spawned (separately, with Spawn) in between. With
// handler, it also writes what the delegate handler that spawn_agent runs
// through records: a delegate trace just after the call starts and a
// delegate_result naming the child just before it returns (at handlerEnd,
// or just before to when handlerEnd is 0). With namePID, the call's result
// artifact names the child's pid, as AOS's spawn_agent output does.
func (b *Builder) SpawnAgent(parent, child, agent string, from, to, handlerEnd float64, handler, namePID bool) {
	b.trace(parent, "tool_call", "spawn_agent agent_id="+agent+" goal=work", from)
	if handler {
		if handlerEnd == 0 {
			handlerEnd = to - 0.001
		}
		b.trace(parent, "delegate", "to="+agent+" goal=work", from+0.001)
		b.trace(parent, "delegate_result", fmt.Sprintf("from=%s pid=%s reason=done", agent, child), handlerEnd)
	}
	b.trace(parent, "tool_result", "spawn_agent ok", to)
	output := map[string]string{"agent_id": agent}
	if namePID {
		output["pid"] = child
	}
	b.artifact(parent, "tool_result", to, map[string]string{"tool": "spawn_agent"}, map[string]any{"tool": "spawn_agent", "output": output})
}

// Delegate records a delegation's start on the delegator.
func (b *Builder) Delegate(parent, agent string, at float64) {
	b.trace(parent, "delegate", "to="+agent+" goal=work", at)
}

// DelegateResult records a delegation's end on the delegator.
func (b *Builder) DelegateResult(parent, child string, at float64) {
	b.trace(parent, "delegate_result", fmt.Sprintf("from=%s pid=%s reason=done", b.agents[child], child), at)
	b.artifact(parent, "delegate_result", at, map[string]string{"agent_id": b.agents[child], "pid": child}, map[string]any{"agent_id": b.agents[child], "pid": child})
}

// AgentRun records an agent's run record at its exit.
func (b *Builder) AgentRun(pid, parent string, at float64) {
	b.artifact(pid, "agent_run", at, map[string]string{"agent_id": b.agents[pid]}, map[string]any{"agent_id": b.agents[pid], "pid": pid, "parent_pid": parent})
}

// Checkpoint records a checkpoint artifact.
func (b *Builder) Checkpoint(pid string, at float64) {
	b.artifact(pid, "checkpoint", at, map[string]string{"kind": "intermediate"}, map[string]any{"messages": []any{}})
}

// RunSpec records the workflow's run spec, made by the root.
func (b *Builder) RunSpec(pid string, at float64) {
	b.artifact(pid, "run_spec", at, nil, map[string]any{"spec": map[string]string{}})
}

// Gate records a workflow gate check on the root.
func (b *Builder) Gate(pid string, at float64) {
	b.trace(pid, "gate_check", "name=g exit=0 want=0", at)
}

// Event records any other kernel event.
func (b *Builder) Event(pid, kind string, at float64, data map[string]string) {
	b.event(pid, kind, at, data)
}

func (b *Builder) artifact(pid, kind string, at float64, metadata map[string]string, payload any) {
	id := fmt.Sprintf("art-%06d", len(b.Artifacts)+1)
	data, _ := json.Marshal(payload)
	sum := sha256.Sum256(data)
	b.Artifacts[id] = artifact.Artifact{ID: id, Type: kind, ProducerPID: pid, Path: "/elsewhere/state/artifacts/payloads/" + id + ".json", SHA256: hex.EncodeToString(sum[:]), Metadata: metadata, CreatedAt: At(at)}
	b.Payloads[id] = data
}

// Write writes the records under stateDir as AOS lays them out. Parts can
// be left out: "kernel", "trace", "calls", "artifacts".
func (b *Builder) Write(stateDir string, without ...string) error {
	skip := map[string]bool{}
	for _, w := range without {
		skip[w] = true
	}
	if !skip["kernel"] {
		if err := writeJSON(filepath.Join(stateDir, "kernel", "events.json"), b.Events); err != nil {
			return err
		}
	}
	if !skip["trace"] {
		if err := writeLines(runlog.Path(stateDir, runlog.TraceFile), b.Trace); err != nil {
			return err
		}
	}
	if !skip["calls"] {
		if err := writeLines(runlog.Path(stateDir, runlog.CallsFile), b.Calls); err != nil {
			return err
		}
	}
	if !skip["artifacts"] {
		if err := writeJSON(filepath.Join(stateDir, "artifacts", "index.json"), b.Artifacts); err != nil {
			return err
		}
		for id, data := range b.Payloads {
			path := filepath.Join(stateDir, "artifacts", "payloads", id+".json")
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				return err
			}
			if err := os.WriteFile(path, data, 0o644); err != nil {
				return err
			}
		}
	}
	return nil
}

// Budget writes a trainrun budget file: one run per (seconds, ended at).
func Budget(path string, runs ...[2]float64) error {
	var lines []map[string]any
	for i, run := range runs {
		lines = append(lines, map[string]any{"run_dir": fmt.Sprintf("/r/runs/ft%d", i+1), "gpu_seconds": run[0],
			"ended": At(run[1]).In(time.FixedZone("PST", -8*3600)).Format("2006-01-02T15:04:05-0700")})
	}
	return writeLines(path, lines)
}

// CardWatch writes a cardwatch.json with the sampler's counts.
func CardWatch(path string, samples, active int, interval float64, from, to float64) error {
	return writeJSON(path, map[string]any{"interval_s": interval, "samples": samples, "active_samples": active,
		"gpu_seconds_observed": float64(active) * interval, "untracked": []any{}, "untracked_count": 0, "error": nil,
		"started": At(from).Format("2006-01-02T15:04:05-0700"), "stopped": At(to).Format("2006-01-02T15:04:05-0700")})
}

// Exit writes a trainrun exit.json for run under runsDir.
func Exit(runsDir, run, status string, seconds float64) error {
	return writeJSON(filepath.Join(runsDir, run, "exit.json"), map[string]any{"status": status, "exit_code": 0, "seconds": seconds, "last_step": 10, "checkpoints": []any{}})
}

func writeJSON(path string, value any) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	data, err := json.MarshalIndent(value, "", " ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func writeLines[T any](path string, lines []T) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	var out []byte
	for _, line := range lines {
		data, err := json.Marshal(line)
		if err != nil {
			return err
		}
		out = append(append(out, data...), '\n')
	}
	return os.WriteFile(path, out, 0o644)
}

// TwoAgent writes the two-agent round the tests and the report use: a
// workflow root (pid-000001), a supervisor (pid-000002) and a trainer
// (pid-000003) it delegates to, whose trainrun call holds the card from 8 s
// to 16 s. Times in seconds from T0:
//
//	pid-000001  0.00 spawn .. 20.00 exit; gate check at 19.50
//	pid-000002  0.01 spawn; model 0.1-2.1; read_file 2.1-2.3; checkpoint 2.31;
//	            model 2.4-4.4; delegate 4.5 .. result 18.0; checkpoint 18.01;
//	            model 18.1-19.1; exit 19.2
//	pid-000003  4.51 spawn; model 4.6-6.6; trainrun 6.7-16.7; checkpoint 16.72;
//	            model 16.8-17.8; exit 17.9
func TwoAgent() *Builder {
	b := New()
	b.Spawn("pid-000001", "", "", 0)
	b.RunSpec("pid-000001", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0.01)
	b.Model("pid-000002", 0.1, 2.1, 1000, 100)
	b.Tool("pid-000002", "read_file path=README.md", 2.1, 2.3)
	b.Checkpoint("pid-000002", 2.31)
	b.Model("pid-000002", 2.4, 4.4, 1200, 120)
	b.Delegate("pid-000002", "trainer", 4.5)
	b.Spawn("pid-000003", "pid-000002", "trainer", 4.51)
	b.Model("pid-000003", 4.6, 6.6, 800, 80)
	b.Tool("pid-000003", "run command=python3 -I trusted/trainrun.py --run-dir runs/ft1 -- python train.py", 6.7, 16.7)
	b.Checkpoint("pid-000003", 16.72)
	b.Model("pid-000003", 16.8, 17.8, 900, 90)
	b.Exit("pid-000003", 17.9, 0)
	b.AgentRun("pid-000003", "pid-000002", 17.9)
	b.DelegateResult("pid-000002", "pid-000003", 18.0)
	b.Checkpoint("pid-000002", 18.01)
	b.Model("pid-000002", 18.1, 19.1, 1500, 50)
	b.Exit("pid-000002", 19.2, 0)
	b.AgentRun("pid-000002", "pid-000001", 19.2)
	b.Gate("pid-000001", 19.5)
	b.Exit("pid-000001", 20.0, 0)
	return b
}

// SleepPoll writes a trainer that launches a run in the background and
// polls it with sleeps while the card is busy from 5 s to 130 s:
//
//	pid-000002  0 spawn; model 0-2; run "bash launch.sh" 2-3; model 3-5;
//	            poll 5-65; model 65-67; poll 67-127; model 127-129;
//	            poll 129-189; model 189-190; exit 191
func SleepPoll() *Builder {
	b := New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "trainer", 0)
	b.Model("pid-000002", 0, 2, 500, 50)
	b.Tool("pid-000002", "run command=bash launch.sh runs/ft1", 2, 3)
	b.Model("pid-000002", 3, 5, 500, 50)
	poll := "run command=sleep 60; tail -n 2 runs/ft1/metrics.jsonl"
	b.Tool("pid-000002", poll, 5, 65)
	b.Model("pid-000002", 65, 67, 500, 50)
	b.Tool("pid-000002", poll, 67, 127)
	b.Model("pid-000002", 127, 129, 500, 50)
	b.Tool("pid-000002", poll, 129, 189)
	b.Model("pid-000002", 189, 190, 500, 50)
	b.Exit("pid-000002", 191, 0)
	b.Exit("pid-000001", 192, 0)
	return b
}
