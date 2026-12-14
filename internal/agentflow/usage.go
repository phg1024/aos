package agentflow

import (
	"fmt"
	"strings"

	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/runtime"
	"aos/internal/statedir"
	"aos/internal/tools"
)

// ProcessUsage reads each process's consumption from its latest checkpoint.
func ProcessUsage(store *artifact.Store) (map[string]runtime.Usage, error) {
	records, err := store.List()
	if err != nil {
		return nil, err
	}
	latest := map[string]string{}
	for _, record := range records {
		if record.Type == "checkpoint" && statedir.Newer(record.ID, latest[record.ProducerPID]) {
			latest[record.ProducerPID] = record.ID
		}
	}
	usage := map[string]runtime.Usage{}
	for pid, id := range latest {
		var session runtime.Session
		if err := store.ReadJSON(id, &session); err != nil {
			return nil, err
		}
		usage[pid] = session.Usage
	}
	return usage, nil
}

// FormatBudget describes consumption against a budget, e.g.
// "steps 7 · tokens 12034/50000 · time 95s/900s strict"; empty when there
// is nothing to show.
func FormatBudget(budget capability.Budget, usage runtime.Usage) string {
	var parts []string
	if usage.Steps > 0 {
		parts = append(parts, fmt.Sprintf("steps %d", usage.Steps))
	}
	if budget.Tokens > 0 {
		parts = append(parts, fmt.Sprintf("tokens %d/%d", usage.Tokens, budget.Tokens))
	} else if usage.Tokens > 0 {
		parts = append(parts, fmt.Sprintf("tokens %d", usage.Tokens))
	}
	if budget.Seconds > 0 {
		time := fmt.Sprintf("time %ds/%ds", int(usage.Seconds), budget.Seconds)
		if budget.StrictTime {
			time += " strict"
		}
		parts = append(parts, time)
	} else if usage.Seconds >= 1 {
		parts = append(parts, fmt.Sprintf("time %ds", int(usage.Seconds)))
	}
	if budget.GPUSeconds > 0 {
		parts = append(parts, fmt.Sprintf("gpu %ds/%ds", int(usage.GPUSeconds), budget.GPUSeconds))
	} else if usage.GPUSeconds >= 1 {
		parts = append(parts, fmt.Sprintf("gpu %ds", int(usage.GPUSeconds)))
	}
	return strings.Join(parts, " · ")
}

// GPUSeconds is, by process, the seconds its run calls held the cards: the
// timing the runtime recorded with each call's outcome, a result, an error or
// a cancellation (tools.RunTiming.GPUMS). No model writes these records.
func GPUSeconds(store *artifact.Store) (map[string]float64, error) {
	records, err := store.List()
	if err != nil {
		return nil, err
	}
	out := map[string]float64{}
	for _, record := range records {
		if record.Metadata["tool"] != "run" {
			continue
		}
		switch record.Type {
		case "tool_result", "tool_error", runtime.ToolCancelledType:
		default:
			continue
		}
		var outcome struct {
			Timing *tools.RunTiming `json:"timing"`
		}
		if err := store.ReadJSON(record.ID, &outcome); err != nil {
			return nil, fmt.Errorf("read %s: %w", record.ID, err)
		}
		if outcome.Timing != nil && outcome.Timing.GPUMS > 0 {
			out[record.ProducerPID] += float64(outcome.Timing.GPUMS) / 1000
		}
	}
	return out, nil
}
