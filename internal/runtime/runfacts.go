package runtime

import (
	"fmt"
	"sort"
	"strconv"
	"strings"

	"aos/internal/artifact"
	"aos/internal/kernel"
	"aos/internal/tools"
)

// RunFacts is the runtime's own record of a process's run calls, from their
// outcome artifacts (tool_result, tool_error, tool_cancelled,
// tool_interrupted), not from anything the process said: how many there
// were, and every one that did not end normally, oldest first.
type RunFacts struct {
	Runs     int       `json:"runs"`
	Abnormal []RunFact `json:"abnormal,omitempty"`
}

// RunFact is one run call that did not end normally: its outcome artifact,
// the tool.started event it answers, the process that made it, how it
// ended, how long the command ran and the command, clipped.
type RunFact struct {
	Artifact string  `json:"artifact"`
	Event    string  `json:"event,omitempty"`
	PID      string  `json:"pid,omitempty"`
	Outcome  string  `json:"outcome"`
	Seconds  float64 `json:"seconds,omitempty"`
	Command  string  `json:"command,omitempty"`
}

// Bounds on what a delegate_result shows of RunFacts: the newest
// maxShownRunFacts abnormal runs, each at most maxRunFactBytes, its command
// clipped at maxRunFactCommand. The record keeps them all.
const (
	maxShownRunFacts  = 8
	maxRunFactBytes   = 200
	maxRunFactCommand = 120
	maxRunFactOutcome = 72
)

// RunOutcome reads record, the outcome artifact of a run call, as a fact,
// and says whether the call ended abnormally:
//   - a tool_result whose gpu_entry status file named a status
//     (tools.EntryOutcome) is judged by that status, normal or not, whatever
//     the command line's exit code (a pipe to tail hides it);
//   - any other tool_result by its exit code: non-zero, or -1 for a command
//     ended by a signal, is abnormal;
//   - a tool_error (a timeout, a refusal), tool_cancelled or
//     tool_interrupted always is.
//
// events gives the tool.started events by ID, for the command of an outcome
// that does not hold it.
func RunOutcome(store *artifact.Store, record artifact.Artifact, events map[string]kernel.Event) (RunFact, bool, error) {
	fact := RunFact{Artifact: record.ID, Event: record.Metadata["intent"], PID: record.ProducerPID}
	if event, ok := events[fact.Event]; ok {
		fact.PID = event.ProcessID
		fact.Command = event.Data["target"]
	}
	abnormal := true
	switch record.Type {
	case "tool_result":
		var result tools.Result
		if err := store.ReadJSON(record.ID, &result); err != nil {
			return RunFact{}, false, err
		}
		if command := result.Output["command"]; command != "" {
			fact.Command = command
		}
		if result.Timing != nil {
			fact.Seconds = float64(result.Timing.ExecMS) / 1000
		}
		code := result.Output["exit_code"]
		entry := result.Entry
		switch {
		case entry != nil && entry.Status != tools.EntryStatusNone && entry.Status != tools.EntryStatusUnknown:
			abnormal = !entry.Normal
			fact.Outcome = fmt.Sprintf("status %s (exit %s)", entry.Status, code)
		default:
			abnormal = code != "0"
			fact.Outcome = "exit " + code
			if entry != nil {
				fact.Outcome += ", status " + entry.Status
			}
		}
	case "tool_error":
		var payload struct {
			Error  string              `json:"error"`
			Timing *tools.RunTiming    `json:"timing"`
			Entry  *tools.EntryOutcome `json:"entry"`
		}
		if err := store.ReadJSON(record.ID, &payload); err != nil {
			return RunFact{}, false, err
		}
		fact.Outcome = "error: " + payload.Error
		if payload.Entry != nil {
			fact.Outcome = "status " + payload.Entry.Status + ", " + fact.Outcome
		}
		if payload.Timing != nil {
			fact.Seconds = float64(payload.Timing.ExecMS) / 1000
		}
	case ToolCancelledType:
		var payload struct {
			Reason string           `json:"reason"`
			Timing *tools.RunTiming `json:"timing"`
		}
		if err := store.ReadJSON(record.ID, &payload); err != nil {
			return RunFact{}, false, err
		}
		fact.Outcome = "cancelled: " + payload.Reason
		if payload.Timing != nil {
			fact.Seconds = float64(payload.Timing.ExecMS) / 1000
		}
	case ToolInterruptedType:
		var payload map[string]string
		if err := store.ReadJSON(record.ID, &payload); err != nil {
			return RunFact{}, false, err
		}
		fact.Outcome = "interrupted: the process died during the call"
		if payload["pid"] != "" {
			fact.PID = payload["pid"]
		}
		if fact.Command == "" {
			fact.Command = payload["target"]
		}
	default:
		return RunFact{}, false, fmt.Errorf("%s is not a tool outcome", record.ID)
	}
	fact.Outcome = clip(oneLine(fact.Outcome), maxRunFactOutcome)
	fact.Command = clip(oneLine(fact.Command), maxRunFactCommand)
	return fact, abnormal, nil
}

// CollectRunFacts is RunFacts over the run calls of the processes in pids
// whose outcome artifact is from on: from's sequence or later (from is an
// ID artifact.Store.NextID gave before the calls). Only calls that started
// count: a repeat the runtime suppressed has a tool_error and no intent.
func CollectRunFacts(store *artifact.Store, k *kernel.Kernel, pids map[string]bool, from string) (*RunFacts, error) {
	start, ok := artifactSequence(from)
	if !ok {
		return nil, fmt.Errorf("artifact ID %q has no sequence", from)
	}
	records, err := store.List()
	if err != nil {
		return nil, err
	}
	var outcomes []artifact.Artifact
	for _, record := range records {
		seq, ok := artifactSequence(record.ID)
		// A call with no intent never ran: the runtime suppressed it as a
		// repeat before it started.
		if !ok || seq < start || record.Metadata["tool"] != "run" || record.Metadata["intent"] == "" {
			continue
		}
		switch record.Type {
		case "tool_result", "tool_error", ToolCancelledType, ToolInterruptedType:
		default:
			continue
		}
		if pids[record.ProducerPID] {
			outcomes = append(outcomes, record)
		}
	}
	sort.Slice(outcomes, func(i, j int) bool {
		a, _ := artifactSequence(outcomes[i].ID)
		b, _ := artifactSequence(outcomes[j].ID)
		return a < b
	})
	facts := &RunFacts{Runs: len(outcomes)}
	if len(outcomes) == 0 {
		return facts, nil
	}
	all, err := k.Events()
	if err != nil {
		return nil, err
	}
	events := map[string]kernel.Event{}
	for _, event := range all {
		if event.Type == ToolStartedEvent {
			events[event.ID] = event
		}
	}
	for _, record := range outcomes {
		fact, abnormal, err := RunOutcome(store, record, events)
		if err != nil {
			return nil, err
		}
		if abnormal {
			facts.Abnormal = append(facts.Abnormal, fact)
		}
	}
	return facts, nil
}

// artifactSequence is the number in an artifact ID (art-000477).
func artifactSequence(id string) (int, bool) {
	n, err := strconv.Atoi(strings.TrimPrefix(id, "art-"))
	return n, err == nil && strings.HasPrefix(id, "art-")
}

// field is what a delegate_result line says of facts, with a leading
// space, or "" when there are none to say (before delegate_runs).
func (facts *RunFacts) field() string {
	if facts == nil {
		return ""
	}
	out := fmt.Sprintf(" runs=%d abnormal=%d", facts.Runs, len(facts.Abnormal))
	if len(facts.Abnormal) == 0 {
		return out
	}
	shown := facts.Abnormal
	var lines []string
	if len(shown) > maxShownRunFacts {
		lines = append(lines, fmt.Sprintf("+%d earlier, all in the delegate_result record", len(shown)-maxShownRunFacts))
		shown = shown[len(shown)-maxShownRunFacts:]
	}
	for _, fact := range shown {
		lines = append(lines, fact.line())
	}
	return out + " abnormal_runs=[recorded by the runtime, not the agent's report: " + strings.Join(lines, "; ") + "]"
}

// line is one fact as a delegate_result shows it, at most maxRunFactBytes.
func (fact RunFact) line() string {
	where := fact.Artifact
	if fact.Event != "" {
		where += " " + fact.Event
	}
	if fact.PID != "" {
		where += " pid=" + fact.PID
	}
	line := fmt.Sprintf("%s: %s after %.0fs: %q", where, fact.Outcome, fact.Seconds, fact.Command)
	return clip(line, maxRunFactBytes)
}

// oneLine is text on one line.
func oneLine(text string) string {
	return strings.Join(strings.Fields(text), " ")
}

// clip is text cut to at most n bytes, at a rune boundary, "..." marking a
// cut.
func clip(text string, n int) string {
	if len(text) <= n {
		return text
	}
	cut := n - 3
	for cut > 0 && cut < len(text) && text[cut]&0xC0 == 0x80 {
		cut--
	}
	return text[:cut] + "..."
}

// outcomeTag is what the message answering a run call carries of record,
// the call's outcome artifact (Message.Outcome): the fact when the call
// ended abnormally (RunOutcome), nil when it ended normally or is not a run
// call that started. pid made the call; command is its command line, for an
// outcome that does not hold it. Nothing is tagged under
// NoCompactionOutcomes or in a frozen probe arm (Recall.NoPromptFraming).
func (r *AgentRuntime) outcomeTag(record artifact.Artifact, pid, command string) (*RunFact, error) {
	intent := record.Metadata["intent"]
	if r.NoCompactionOutcomes || r.Recall.NoPromptFraming || record.Metadata["tool"] != "run" || intent == "" {
		return nil, nil
	}
	events := map[string]kernel.Event{intent: {ID: intent, ProcessID: pid, Data: map[string]string{"target": command}}}
	fact, abnormal, err := RunOutcome(r.Artifacts, record, events)
	if err != nil || !abnormal {
		return nil, err
	}
	return &fact, nil
}

// Line is the outcome as the archive index shows it, at most
// maxRunFactBytes: the message's number, the outcome artifact and the
// tool.started event, how the run ended, after how long, and its command.
func (o ArchivedOutcome) Line() string {
	where := o.Artifact
	if o.Event != "" {
		where += ", " + o.Event
	}
	return clip(fmt.Sprintf("msg %d (%s): %s after %.0fs: %q", o.Seq, where, o.Outcome, o.Seconds, o.Command), maxRunFactBytes)
}
