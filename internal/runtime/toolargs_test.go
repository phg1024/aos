package runtime_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"aos/internal/runtime"
	"aos/internal/tools"
)

// A call holding an arg its tool does not read is refused before any intent
// or effect, and the error names the args the tool does read. An action's
// notes, taken among the args of a flat tool action, are no such arg.
func TestUnknownToolArgsAreRefused(t *testing.T) {
	f := newRecoveryFixture(t)
	process := f.spawn(t)
	noted := filepath.Join(f.workspace, "noted.txt")
	edited := filepath.Join(f.workspace, "read.txt")
	if err := os.WriteFile(edited, []byte("old"), 0o644); err != nil {
		t.Fatal(err)
	}
	agent := f.runtime(steps(
		toolAction("write_file", map[string]string{"path": noted, "content": "x", "args_note": "why"}),
		toolAction("read_file", map[string]string{"path": edited, "start_line": "1", "end_line": "9"}),
		toolAction("search_memory", map[string]string{"query": "x", "scope": "all"}),
		toolAction("run", map[string]string{"command": "true", "notes": "a flat action's notes"}),
	))
	var refused []error
	_, err := agent.RunWithOptions(context.Background(), process.PID, nil, runtime.RunOptions{
		ContinueOnToolError: true,
		OnToolError:         func(_ runtime.ToolCall, err error) { refused = append(refused, err) },
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(refused) != 3 {
		t.Fatalf("refused = %v, want three", refused)
	}
	for i, want := range []string{
		`write_file does not read "args_note", so the call did not run; takes only content, path`,
		`read_file does not read "end_line", "start_line", so the call did not run; takes only limit, offset, path`,
		`search_memory does not read "scope", so the call did not run; takes only limit, query`,
	} {
		if !errors.Is(refused[i], runtime.ErrUnknownToolArgs) || !strings.HasSuffix(refused[i].Error(), want) {
			t.Fatalf("refusal %d = %v, want %s", i, refused[i], want)
		}
	}
	if _, err := os.Stat(noted); !os.IsNotExist(err) {
		t.Fatalf("the refused write ran: %v", err)
	}
	intents := f.events(t, runtime.ToolStartedEvent)
	if len(intents) != 1 || intents[0].Data["tool"] != "run" {
		t.Fatalf("only run should record an intent: %+v", intents)
	}
}

// A replay of a record made before the check runs such a call, ignoring the
// arg, as it ran.
func TestUnknownToolArgsRunWithoutTheCheck(t *testing.T) {
	f := newRecoveryFixture(t)
	process := f.spawn(t)
	noted := filepath.Join(f.workspace, "noted.txt")
	agent := f.runtime(steps(toolAction("write_file", map[string]string{"path": noted, "content": "x", "args_note": "why"})))
	agent.NoToolArgCheck = true
	if _, err := agent.RunWithOptions(context.Background(), process.PID, nil, runtime.RunOptions{ContinueOnToolError: true}); err != nil {
		t.Fatal(err)
	}
	if body, err := os.ReadFile(noted); err != nil || string(body) != "x" {
		t.Fatalf("without the check the write runs: %q %v", body, err)
	}
}

// Every tool of the tools package has its args listed, and ToolArgs finds them.
func TestToolArgsCoverTheToolsPackage(t *testing.T) {
	for _, tool := range []string{"read_file", "write_file", "edit_file", "list_dir", "find_files", "run", "web_search", "web_fetch"} {
		args, ok := runtime.ToolArgs(tool)
		want, _ := tools.Args(tool)
		if !ok || len(args) == 0 || strings.Join(args, ",") != strings.Join(want, ",") {
			t.Fatalf("%s: %v %v", tool, args, ok)
		}
	}
	if _, ok := runtime.ToolArgs("no_such_tool"); ok {
		t.Fatal("an unknown tool has no args to check; it is refused where it would run")
	}
}
