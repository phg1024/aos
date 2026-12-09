package runtime

import (
	"errors"
	"fmt"
	"sort"
	"strings"

	"aos/internal/tools"
)

// ErrUnknownToolArgs refuses a tool call that holds an arg its tool does not
// read. Such an arg would be ignored, and the agent would believe the tool
// did something it did not, so the call is refused before any intent is
// recorded or anything runs.
var ErrUnknownToolArgs = errors.New("unknown tool args")

// runtimeToolArgs lists the args each runtime tool reads, aliases included
// (message_agent's pid for to, read_artifact's artifact_id for id).
var runtimeToolArgs = map[string][]string{
	"spawn_agent":      {"agent_id", "goal", "artifacts"},
	"message_agent":    {"to", "pid", "body", "artifacts"},
	"await_agent":      {"pid"},
	"await_agents":     {"pids", "mode"},
	"integrate":        {"patches"},
	"verify":           {},
	"checkpoint":       {},
	"list_artifacts":   {"type", "producer_pid", "scope"},
	"publish_artifact": {"type", "body", "path", "ref", "parents", "lineage"},
	"read_artifact":    {"id", "artifact_id", "offset", "limit"},
	"read_memory":      {"from", "to", "artifact_id", "offset"},
	"search_memory":    {"query", "limit"},
	"update_memory":    {"section", "key", "content", "evidence", "delete"},
	"index_memory":     {"index"},
	"acquire_lease":    {"resource", "ttl"},
	"release_lease":    {"resource"},
}

// notesArg is an action's own field. A tool action written flat, with its
// args beside type and name, has notes taken among the args, so no tool
// refuses it.
const notesArg = "notes"

// ToolArgs returns, sorted, the args tool reads, and whether the tool is
// known; an unknown tool is refused where it would run.
func ToolArgs(tool string) ([]string, bool) {
	if args, ok := tools.Args(tool); ok {
		return args, true
	}
	args, ok := runtimeToolArgs[tool]
	if !ok {
		return nil, false
	}
	out := append([]string(nil), args...)
	sort.Strings(out)
	return out, true
}

// checkToolArgs refuses call if it holds an arg its tool does not read,
// naming the ones it does. With async children on, spawn_agent also reads
// async; with workers, write_paths and assignment.
func checkToolArgs(call ToolCall, async, workers bool) error {
	accepted, ok := ToolArgs(call.Name)
	if !ok {
		return nil
	}
	if async && call.Name == "spawn_agent" {
		accepted = append(accepted, "async")
		sort.Strings(accepted)
	}
	if workers && call.Name == "spawn_agent" {
		accepted = append(accepted, "write_paths", "assignment")
		sort.Strings(accepted)
	}
	known := make(map[string]bool, len(accepted))
	for _, arg := range accepted {
		known[arg] = true
	}
	var unknown []string
	for arg := range call.Args {
		if !known[arg] && arg != notesArg {
			unknown = append(unknown, fmt.Sprintf("%q", arg))
		}
	}
	if len(unknown) == 0 {
		return nil
	}
	sort.Strings(unknown)
	takes := "takes no args"
	if len(accepted) > 0 {
		takes = "takes only " + strings.Join(accepted, ", ")
	}
	return fmt.Errorf("%w: %s does not read %s, so the call did not run; %s", ErrUnknownToolArgs, call.Name, strings.Join(unknown, ", "), takes)
}
