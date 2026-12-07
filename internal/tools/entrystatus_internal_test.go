package tools

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
	"aos/internal/sandbox"
)

// statusWorld is entryWorld with an interpreter that acts as Ch 14's trainrun does at its end: it writes
// --status S, if given, to <--run-dir>/exit.json by a rename, then exits --code N. With --late, it also leaves a
// child in the background, holding none of the call's output, that writes status "late" after --late seconds. With --sleep, it sleeps first.
func statusWorld(t *testing.T) (entryWorld, *Runtime, func(set capability.Set, command string) (Result, error)) {
	t.Helper()
	w := newEntryWorld(t)
	interpreter := `#!/bin/sh
dir=""; status=""; code=0; late=""; nap=""; inplace=""
while [ $# -gt 0 ]; do
  case "$1" in
    --run-dir) dir="$2"; shift;;
    --run-dir=*) dir="${1#--run-dir=}";;
    --status) status="$2"; shift;;
    --code) code="$2"; shift;;
    --late) late="$2"; shift;;
    --sleep) nap="$2"; shift;;
    --in-place) inplace=1;;
    --) break;;
  esac
  shift
done
[ -n "$nap" ] && sleep "$nap"
mkdir -p "$dir"
if [ -n "$status" ] && [ -n "$inplace" ]; then printf '{"status": "%s"}' "$status" > "$dir/exit.json"
elif [ -n "$status" ]; then printf '{"status": "%s", "seconds": 1.5}' "$status" > "$dir/exit.json.tmp" && mv "$dir/exit.json.tmp" "$dir/exit.json"; fi
if [ -n "$late" ]; then (sleep "$late"; printf '{"status": "late"}' > "$dir/exit.json") > /dev/null 2>&1 & fi
exit "$code"
`
	if err := os.WriteFile(w.python, []byte(interpreter), 0o755); err != nil {
		t.Fatal(err)
	}
	w.entry.Status = &capability.EntryStatus{RunDirFlag: "--run-dir", File: "exit.json", Field: "status", Normal: []string{"ok"}}
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	r.ResolveGPUs = func([]string) ([]string, error) { return []string{"/dev/nvidia0"}, nil }
	r.Confine = func(ctx context.Context, p sandbox.Policy, dir, command string) (*exec.Cmd, error) {
		cmd := exec.CommandContext(ctx, "sh", "-c", command)
		cmd.Dir, cmd.Env = dir, p.Environment(os.Environ())
		return cmd, nil
	}
	run := func(set capability.Set, command string) (Result, error) {
		return r.Execute(Request{Tool: "run", Args: map[string]string{"command": command, "timeout": "20"}, PID: "pid-1",
			Mounts: w.mounts, CapabilitySet: set})
	}
	return w, r, run
}

// The entry's status file is read when the call returns, and judged by the declaration's normal statuses,
// whatever the command line's exit code: a pipe to tail hides trainrun's.
func TestTheEntrysStatusFileIsRead(t *testing.T) {
	w, _, run := statusWorld(t)
	entry := filepath.Join(w.trusted, "bin", "python") + " -I -B " + w.trainrun
	runs := filepath.Join(w.ws, "runs")
	for _, test := range []struct {
		name, command, status, exit, why string
		normal                           bool
	}{
		{"killed", entry + " --run-dir " + runs + "/a --status killed --code 9", "killed", "9", "", false},
		{"ok", entry + " --run-dir " + runs + "/b --status ok", "ok", "0", "", true},
		{"a planned timeout is not normal", entry + " --run-dir " + runs + "/c --status timeout --code 5", "timeout", "5", "", false},
		{"killed, piped to tail", entry + " --run-dir " + runs + "/d --status killed --code 9 2>&1 | tail -5", "killed", "0", "", false},
		{"the flag written with =", entry + " --run-dir=" + runs + "/e --status killed --code 9", "killed", "9", "", false},
		{"a cd and a variable, as smoke A 5",
			"cd " + w.ws + "; W=$PWD; " + entry + " --run-dir $W/runs/f --status killed --code 9 -- x --run-dir /elsewhere > $W/f.log 2>&1; echo EXIT=$?; tail -c 100 $W/f.log",
			"killed", "0", "", false},
		{"a relative run directory after cd", "cd " + runs + " && " + entry + " --run-dir g --status nan --code 6", "nan", "6", "", false},
		{"no status file written", entry + " --run-dir " + runs + "/h --code 1", EntryStatusNone, "1", "the entry wrote no status file during the call", false},
		{"a variable the line does not set", entry + " --run-dir $HOME/runs/i --status ok", EntryStatusUnknown, "0", "the word $HOME/runs/i has $HOME, which the line does not set", false},
		{"no run directory", entry + " --status ok", EntryStatusUnknown, "0", "the entry's command has no --run-dir", false},
		{"a status that is not a word", entry + " --run-dir " + runs + "/j --status a/b", EntryStatusUnknown, "0", "is not a word", false},
		{"outside every mount", entry + " --run-dir " + t.TempDir() + "/k --status ok", EntryStatusUnknown, "0", "is not readable by the run's process", false},
	} {
		t.Run(test.name, func(t *testing.T) {
			result, err := run(w.set(), test.command)
			if err != nil {
				t.Fatal(err)
			}
			got := result.Entry
			if got == nil || got.Status != test.status || got.Normal != test.normal || !strings.Contains(got.Why, test.why) {
				t.Fatalf("entry = %+v, want status %q normal %t why %q; output %v", got, test.status, test.normal, test.why, result.Output)
			}
			if result.Output["entry_status"] != test.status || result.Output["exit_code"] != test.exit {
				t.Fatalf("entry_status %q exit_code %q", result.Output["entry_status"], result.Output["exit_code"])
			}
		})
	}
	// Not the entry, or no status declared, or the switch off: nothing is read or shown.
	script := filepath.Join(w.ws, "s.sh")
	if err := os.WriteFile(script, []byte("exit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	undeclared := w.set()
	undeclared.GPUEntry = &capability.GPUEntry{Name: w.entry.Name, Interpreter: w.entry.Interpreter, Script: w.entry.Script, Flags: w.entry.Flags, Filters: w.entry.Filters}
	for name, call := range map[string]func() (Result, error){
		"not the entry":     func() (Result, error) { return run(w.set(), "/bin/sh "+script) },
		"no status":         func() (Result, error) { return run(undeclared, entry+" --run-dir "+runs+"/l --status ok") },
		"the switch is off": func() (Result, error) { return runOff(t, w, entry+" --run-dir "+runs+"/m --status ok") },
	} {
		result, err := call()
		if err != nil || result.Entry != nil || result.Output["entry_status"] != "" {
			t.Fatalf("%s: %v %+v %v", name, err, result.Entry, result.Output)
		}
	}
}

func runOff(t *testing.T, w entryWorld, command string) (Result, error) {
	t.Helper()
	_, r, _ := statusWorld(t)
	return r.Execute(Request{Tool: "run", Args: map[string]string{"command": command, "timeout": "20"}, PID: "pid-1",
		Mounts: w.mounts, CapabilitySet: w.set(), NoEntryStatus: true})
}

// A reused run directory: the status file an earlier run left is not this call's. It is "none" unless the
// entry wrote it again during the call, by a rename as trainrun does or in place.
func TestAnEarlierRunsStatusFileIsNotThisCalls(t *testing.T) {
	w, _, run := statusWorld(t)
	entry := filepath.Join(w.trusted, "bin", "python") + " -I -B " + w.trainrun
	dir := filepath.Join(w.ws, "runs", "reused")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	old := filepath.Join(dir, "exit.json")
	if err := os.WriteFile(old, []byte(`{"status": "ok"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	result, err := run(w.set(), entry+" --run-dir "+dir+" --code 1")
	if err != nil || result.Entry == nil || result.Entry.Status != EntryStatusNone || !strings.Contains(result.Entry.Why, "from before the call") {
		t.Fatalf("an earlier run's file: %v %+v", err, result.Entry)
	}
	result, err = run(w.set(), entry+" --run-dir "+dir+" --status killed --code 9")
	if err != nil || result.Entry == nil || result.Entry.Status != "killed" {
		t.Fatalf("rewritten by a rename: %v %+v", err, result.Entry)
	}
	// Rewritten in place: the same file, same size, a newer mtime.
	if err := os.WriteFile(old, []byte(`{"status": "ok000"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	past := time.Now().Add(-time.Hour)
	if err := os.Chtimes(old, past, past); err != nil {
		t.Fatal(err)
	}
	result, err = run(w.set(), entry+" --run-dir "+dir+" --status nan00 --in-place --code 6")
	if err != nil || result.Entry == nil || result.Entry.Status != "nan00" {
		t.Fatalf("rewritten in place: %v %+v", err, result.Entry)
	}
}

// The file is read once the call's processes have ended and before the call returns: a child the entry left
// in the background ends with the call and never writes, and a write after the call returns changes nothing
// recorded.
func TestTheStatusIsReadBeforeTheCallReturns(t *testing.T) {
	w, _, run := statusWorld(t)
	entry := filepath.Join(w.trusted, "bin", "python") + " -I -B " + w.trainrun
	dir := filepath.Join(w.ws, "runs", "a")
	result, err := run(w.set(), entry+" --run-dir "+dir+" --status killed --code 9 --late 0.3")
	if err != nil || result.Entry == nil || result.Entry.Status != "killed" {
		t.Fatalf("%v %+v", err, result.Entry)
	}
	// A sibling writes after the call returned.
	if err := os.WriteFile(filepath.Join(dir, "exit.json"), []byte(`{"status": "ok"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	time.Sleep(600 * time.Millisecond)
	if data, _ := os.ReadFile(filepath.Join(dir, "exit.json")); string(data) != `{"status": "ok"}` {
		t.Fatalf("the background child outlived the call: %s", data)
	}
	if result.Entry.Status != "killed" || result.Output["entry_status"] != "killed" {
		t.Fatalf("the recorded status changed: %+v", result.Entry)
	}
}

// A call cut off by its timeout returns the status with its error: the entry, stopped, wrote none.
func TestATimedOutCallHasNoStatus(t *testing.T) {
	w, r, _ := statusWorld(t)
	entry := filepath.Join(w.trusted, "bin", "python") + " -I -B " + w.trainrun
	result, err := r.Execute(Request{Tool: "run", Args: map[string]string{"command": entry + " --run-dir " + w.ws + "/runs/t --sleep 5 --status ok", "timeout": "1"},
		PID: "pid-1", Mounts: w.mounts, CapabilitySet: w.set()})
	if err == nil || !strings.Contains(err.Error(), "timed out") {
		t.Fatalf("err = %v", err)
	}
	if result.Entry == nil || result.Entry.Status != EntryStatusNone {
		t.Fatalf("entry = %+v", result.Entry)
	}
}

func TestEntryStatusDeclarations(t *testing.T) {
	for _, test := range []struct {
		status capability.EntryStatus
		why    string
	}{
		{capability.EntryStatus{RunDirFlag: "--run-dir", File: "exit.json", Field: "status"}, ""},
		{capability.EntryStatus{RunDirFlag: "run-dir", File: "exit.json", Field: "status"}, "is not an option"},
		{capability.EntryStatus{RunDirFlag: "--run-dir=", File: "exit.json", Field: "status"}, "is not an option"},
		{capability.EntryStatus{RunDirFlag: "--run-dir", File: "../exit.json", Field: "status"}, "is not a file name"},
		{capability.EntryStatus{RunDirFlag: "--run-dir", File: "..", Field: "status"}, "is not a file name"},
		{capability.EntryStatus{RunDirFlag: "--run-dir", File: "exit.json"}, "field is empty"},
	} {
		if got := test.status.Problem(); test.why == "" && got != "" || test.why != "" && !strings.Contains(got, test.why) {
			t.Errorf("%+v: %q, want %q", test.status, got, test.why)
		}
	}
}
