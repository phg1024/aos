package agentflow

import (
	"slices"
	"strings"
	"testing"

	"aos/internal/runtime"
)

// Every arg the prompt names for a tool is one the runtime lets through, so
// no agent is refused for an arg it was told to use.
func TestPromptToolArgsAreAccepted(t *testing.T) {
	named := map[string][]string{"read_file": {"offset", "limit"}}
	for tool, args := range toolArgs {
		for _, arg := range strings.FieldsFunc(args, func(r rune) bool { return r == ',' || r == '|' }) {
			named[tool] = append(named[tool], strings.TrimSuffix(strings.TrimSpace(arg), "?"))
		}
	}
	// What handles add to the prompt.
	named["spawn_agent"] = append(named["spawn_agent"], "artifacts")
	named["message_agent"] = append(named["message_agent"], "artifacts")
	named["read_artifact"] = []string{"id", "offset", "limit"}
	for tool, args := range named {
		accepted, ok := runtime.ToolArgs(tool)
		if !ok {
			t.Fatalf("the runtime knows no args for %s", tool)
		}
		for _, arg := range args {
			if !slices.Contains(accepted, arg) {
				t.Fatalf("the prompt names %s's %q, which the runtime refuses (it takes %v)", tool, arg, accepted)
			}
		}
	}
}
