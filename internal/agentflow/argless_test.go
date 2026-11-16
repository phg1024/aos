package agentflow_test

import (
	"testing"

	"aos/internal/agentflow"
)

// smoke-1: a model put run's command beside the tool's name instead of in args. The nested shape dropped it,
// and run refused the call ("run requires command"); the generic shape reads it as an arg. A tool that takes no
// args still parses.
func TestArgsBesideTheToolsNameAreRead(t *testing.T) {
	got, ok := agentflow.ParseReply(`{"action":{"type":"tool","notes":"check sizes","tool_call":{"name":"run","command":"ls -la frozen","timeout":"60s"}}}`)
	if !ok || got.Action.ToolCall == nil || got.Action.ToolCall.Name != "run" {
		t.Fatalf("not a run call: %+v, %v", got, ok)
	}
	if args := got.Action.ToolCall.Args; args["command"] != "ls -la frozen" || args["timeout"] != "60s" {
		t.Fatalf("args beside the name were dropped: %v", args)
	}
	if got.Action.Notes != "check sizes" {
		t.Fatalf("notes: %q", got.Action.Notes)
	}
	bare, ok := agentflow.ParseReply(`{"action":{"type":"tool","tool_call":{"name":"list_artifacts"}}}`)
	if !ok || bare.Action.ToolCall == nil || bare.Action.ToolCall.Name != "list_artifacts" || len(bare.Action.ToolCall.Args) != 0 {
		t.Fatalf("an argless call: %+v, %v", bare, ok)
	}
	normal, ok := agentflow.ParseReply(`{"action":{"type":"tool","tool_call":{"name":"read_file","args":{"path":"/w/a.txt"}}}}`)
	if !ok || normal.Action.ToolCall.Args["path"] != "/w/a.txt" {
		t.Fatalf("a call with args: %+v, %v", normal, ok)
	}
}
