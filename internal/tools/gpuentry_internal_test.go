package tools

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
	"aos/internal/sandbox"
)

// entryWorld is a read-only "trusted" mount holding an interpreter (a shell script that prints what the run
// was given) and trainrun.py, and a writable "ws" mount, for gpu_entry's tests.
type entryWorld struct {
	trusted, ws, python, trainrun string
	mounts                        []capability.Mount
	entry                         *capability.GPUEntry
}

func newEntryWorld(t *testing.T) entryWorld {
	t.Helper()
	w := entryWorld{trusted: t.TempDir(), ws: t.TempDir()}
	w.python = filepath.Join(w.trusted, "bin", "python3.11")
	w.trainrun = filepath.Join(w.trusted, "trainrun.py")
	if err := os.MkdirAll(filepath.Dir(w.python), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(w.python, []byte("#!/bin/sh\nprintf '%s|%s|' \"${CUDA_VISIBLE_DEVICES-unset}\" \"$AOS_GPU_WITHHELD\"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	// The env's python is a link to python3.11 beside it, as a conda env's is.
	if err := os.Symlink("python3.11", filepath.Join(w.trusted, "bin", "python")); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(w.trainrun, []byte("# trainrun\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	w.mounts = []capability.Mount{{Name: "ws", HostPath: w.ws}, {Name: "code", HostPath: w.trusted, ReadOnly: true}}
	w.entry = &capability.GPUEntry{Name: "trainrun", Interpreter: filepath.Join(w.trusted, "bin", "python"),
		Script: w.trainrun, Flags: []string{"-I", "-B"}, Filters: []string{lookPath(t, "tail"), lookPath(t, "head")}}
	return w
}

func lookPath(t *testing.T, name string) string {
	t.Helper()
	path, err := exec.LookPath(name)
	if err != nil {
		t.Skipf("no %s here: %v", name, err)
	}
	return path
}

func (w entryWorld) set() capability.Set {
	return capability.Set{Tools: []string{"run"}, ReadPaths: []string{w.ws, w.trusted}, WritePaths: []string{w.ws},
		AllowGPU: []string{"GPU-here"}, GPUEntry: w.entry}
}

// The match: one simple command, the entry's interpreter, allowed flags, the entry's script, both named from
// the read-only mount; then any arguments and file redirections. Everything else is not the entry.
func TestGPUEntryMatch(t *testing.T) {
	w := newEntryWorld(t)
	py, tr := filepath.Join(w.trusted, "bin", "python"), w.trainrun
	args := " --run-dir " + w.ws + "/runs/a --timeout 600 -- " + py + " -I -B " + w.ws + "/candidate/train.py lr=1e-4"
	// A copy of trainrun.py, a link to it and a link to its directory, all in the writable mount.
	copied := filepath.Join(w.ws, "trainrun.py")
	if err := os.WriteFile(copied, []byte("# trainrun\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	linked := filepath.Join(w.ws, "tr.py")
	if err := os.Symlink(tr, linked); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(w.trusted, filepath.Join(w.ws, "code")); err != nil {
		t.Fatal(err)
	}
	pylink := filepath.Join(w.ws, "python")
	if err := os.Symlink(py, pylink); err != nil {
		t.Fatal(err)
	}
	// A tail the run wrote: a copy of the real one in the writable mount.
	if data, err := os.ReadFile(w.entry.Filters[0]); err != nil || os.WriteFile(filepath.Join(w.ws, "tail"), data, 0o755) != nil {
		t.Fatal(err)
	}
	other := filepath.Join(w.trusted, "bin", "other")
	if err := os.WriteFile(other, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name, command, wants string
	}{
		{"the entry", py + " -I -B " + tr + args, ""},
		{"the interpreter by its real name", w.python + " -I -B " + tr + args, ""},
		{"fewer flags", py + " -I " + tr + args, ""},
		{"output to a file", py + " -I -B " + tr + args + " > " + w.ws + "/runs/a.log 2>&1", ""},
		{"a copy in writable space", py + " -I -B " + copied + args, "the script " + copied + " is not " + tr},
		{"a link in writable space", py + " -I -B " + linked + args, "does not lie in a read-only mount"},
		{"a directory link in writable space", py + " -I -B " + filepath.Join(w.ws, "code", "trainrun.py") + args, "does not lie in a read-only mount"},
		{"the interpreter through a link in writable space", pylink + " -I -B " + tr + args, "does not lie in a read-only mount"},
		{"another interpreter", other + " -I -B " + tr + args, "the interpreter " + other + " is not"},
		{"a relative script", py + " -I -B trainrun.py" + args, "is not an absolute path"},
		{"an interpreter by name", "python -I -B " + tr + args, "the interpreter python is not an absolute path"},
		{"a module", py + " -I -B -m flowkpt.evaluate --checkpoint c", "the interpreter option -m is not one of [-I -B]"},
		{"code on the command line", py + " -c print " + tr, "the interpreter option -c is not one of"},
		{"no script", py + " -I -B", "no script after the interpreter"},
		{"a shell wrapper", "bash -c '" + py + " -I -B " + tr + args + "'", "the command line has quotes"},
		{"a script run by the shell", "sh " + w.ws + "/eval.sh", "the interpreter sh is not an absolute path"},
		{"a shell script by path", "/bin/sh " + w.ws + "/eval.sh", "the interpreter /bin/sh is not"},
		{"an assignment before it", "LD_PRELOAD=" + w.ws + "/x.so " + py + " -I -B " + tr + args, "a command with assignments before it"},
		{"a variable in its arguments", py + " -I -B " + tr + " --run-dir $HOME/runs/a", ""},
		{"a substitution", py + " -I -B " + tr + " --run-dir `id`", "the command line has backticks"},
		{"a command substitution", py + " -I -B " + tr + " --run-dir $(id)", "the command line has $ "},
		{"braces", py + " -I -B " + tr + " --run-dir ${HOME}", "the command line has $ "},
		{"the pid", py + " -I -B " + tr + " --run-dir $$", "the command line has $ "},
		{"a run on failure", py + " -I -B " + tr + args + " || echo failed", "the command line has || "},
		// The agents' own trainrun calls in the two live smokes (ch14-smokes-run-calls.jsonl), ws and the trusted
		// code dir put back in: arm A's five and the arm B evaluator's, whose trainrun ran a shell script.
		{"smoke A 1: cd, then a pipe to tail", "cd " + w.ws + " && " + py + " -I -B " + tr + args + " 2>&1 | tail -40", ""},
		{"smoke A 2: cd into the candidate", "cd " + w.ws + "/candidate && " + py + " -I -B " + tr + args + " 2>&1 | tail -25", ""},
		{"smoke A 3: alone", py + " -I -B " + tr + args, ""},
		{"smoke A 5: a variable for the workspace",
			"cd " + w.ws + "; W=$PWD; " + py + " -I -B " + tr + " --run-dir $W/runs/r4 --timeout 3000 -- " + py +
				" -I -B $W/candidate/train.py run_dir=$W/runs/r4 > $W/runs/r4.log 2>&1; echo EXIT=$?; tail -c 600 $W/runs/r4.log", ""},
		{"smoke B: trainrun runs a shell script", py + " -I -B " + tr + " --run-dir " + w.ws + "/runs/e -- /bin/sh " + w.ws + "/eval.sh", ""},
		{"head, by its path", py + " -I -B " + tr + args + " | " + w.entry.Filters[1] + " -3", ""},
		// Beside the entry, nothing that starts another program.
		{"another program after it", py + " -I -B " + tr + args + "; " + py + " -I -B " + w.ws + "/x.py",
			"the command line has 2 commands that are not cd, echo, an assignment or a filter"},
		{"a pipe into python", py + " -I -B " + tr + args + " | " + py + " -I -B " + w.ws + "/x.py", "2 commands that are not"},
		{"a pipe into sed", py + " -I -B " + tr + args + " | sed -n 1p", "2 commands that are not"},
		{"the entry twice", py + " -I -B " + tr + args + " && " + py + " -I -B " + tr + args, "2 commands that are not"},
		{"export", "export X=1; " + py + " -I -B " + tr + args, "2 commands that are not"},
		{"only cd", "cd " + w.ws, "nothing on the command line runs it"},
		{"cd, then a script", "cd " + w.ws + " && sh eval.sh", "the interpreter sh is not an absolute path"},
		{"PATH changed", "PATH=" + w.ws + ":$PATH; " + py + " -I -B " + tr + args + " | tail -1", "the assignment PATH=" + w.ws + ":$PATH changes PATH"},
		{"a library preloaded", "LD_PRELOAD=" + w.ws + "/x.so; " + py + " -I -B " + tr + args, "changes LD_PRELOAD"},
		{"IFS", "IFS=/; " + py + " -I -B " + tr + args, "changes IFS"},
		{"an assignment before a filter", py + " -I -B " + tr + args + " | X=1 tail -1", "a command with assignments before it"},
		{"the interpreter in a variable", "P=" + py + "; $P -I -B " + tr + args, "the command $P is an expansion"},
		{"the script in a variable", "T=" + tr + "; " + py + " -I -B $T" + args, "the word $T has an expansion"},
		{"an option in a variable", "O=-c; " + py + " $O " + tr + args, "the word $O has an expansion"},
		{"a tail in writable space", py + " -I -B " + tr + args + " | " + w.ws + "/tail -1", "the program " + w.ws + "/tail"},
		{"a relative tail", py + " -I -B " + tr + args + " | bin/tail -1", "the program bin/tail is not an absolute path"},
	} {
		t.Run(test.name, func(t *testing.T) {
			got := gpuEntryMissing(Request{CapabilitySet: w.set(), Mounts: w.mounts}, test.command)
			if test.wants == "" {
				if got != "" {
					t.Fatalf("refused: %s", got)
				}
				return
			}
			if !strings.HasPrefix(got, "the card is reachable only with trainrun as the run's command (") || !strings.Contains(got, test.wants) {
				t.Fatalf("got %q, want %q", got, test.wants)
			}
		})
	}
	// No entry, or no card: nothing to match.
	open := w.set()
	open.GPUEntry = nil
	if got := gpuEntryMissing(Request{CapabilitySet: open, Mounts: w.mounts}, "bash -c 'x'"); got != "" {
		t.Fatalf("without an entry: %s", got)
	}
	none := w.set()
	none.AllowGPU = nil
	if got := gpuEntryMissing(Request{CapabilitySet: none, Mounts: w.mounts}, "bash -c 'x'"); got != "" {
		t.Fatalf("without a card: %s", got)
	}
	// The script's own mount writable: a link or a copy there could be swapped, so it does not match.
	writable := append([]capability.Mount{}, w.mounts...)
	writable[1].ReadOnly = false
	if got := gpuEntryMissing(Request{CapabilitySet: w.set(), Mounts: writable}, py+" -I -B "+tr+args); !strings.Contains(got, "does not lie in a read-only mount") {
		t.Fatalf("a writable mount: %q", got)
	}
}

// A filter named bare is found on the run's PATH as the shell finds it: a directory the run can write, or a
// relative one, before the filter's own makes the line not the entry's, since the run could put a tail there.
func TestGPUEntryFilterOnPath(t *testing.T) {
	w := newEntryWorld(t)
	line := filepath.Join(w.trusted, "bin", "python") + " -I -B " + w.trainrun + " --run-dir x 2>&1 | tail -5"
	system := filepath.Dir(w.entry.Filters[0])
	for _, test := range []struct{ name, path, wants string }{
		{"the system's", system, ""},
		{"the workspace first", w.ws + string(os.PathListSeparator) + system, "the run's PATH has " + w.ws + ", which the run can write, before tail is found"},
		{"a relative directory first", "bin" + string(os.PathListSeparator) + system, `the run's PATH has the relative directory "bin" before tail is found`},
		{"the workspace after", system + string(os.PathListSeparator) + w.ws, ""},
		{"no tail", w.trusted, "the program tail is not on the run's PATH"},
	} {
		t.Run(test.name, func(t *testing.T) {
			got := gpuEntryLine(*w.entry, line, w.mounts, test.path, map[string]bool{})
			if test.wants == "" && got != "" || !strings.Contains(got, test.wants) {
				t.Fatalf("got %q, want %q", got, test.wants)
			}
		})
	}
	// tail, from another directory than the filter's: not the filter.
	other := filepath.Join(w.trusted, "bin")
	if err := os.WriteFile(filepath.Join(other, "tail"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if got := gpuEntryLine(*w.entry, line, w.mounts, other+string(os.PathListSeparator)+system, nil); !strings.Contains(got, "the program tail is not the entry or one of the filters") {
		t.Fatalf("another tail: %q", got)
	}
	// The run's own environment: no assignment may change a name in it.
	if got := gpuEntryLine(*w.entry, "W=x; "+line, w.mounts, system, map[string]bool{"W": true}); !strings.Contains(got, "the assignment W=x changes W") {
		t.Fatalf("an environment name: %q", got)
	}
	for _, name := range []string{"PATH", "CUDA_VISIBLE_DEVICES", GPUWithheldEnv, "TMPDIR", "LD_PRELOAD", "DYLD_INSERT_LIBRARIES", "HOME"} {
		if !gpuRunEnvironment()[name] {
			t.Errorf("gpuRunEnvironment lacks %s", name)
		}
	}
}

// Book, after arm B's smoke: the evaluator held the lease and ran its own script on the card outside trainrun.
// With gpu_entry the card goes only to the entry's command: a lease held without the entry gives no card, the
// entry without a lease gives none, and the entry under a lease gets the card's devices. Unconfined, a command
// that is not the entry is refused.
func TestGPUEntryOnRun(t *testing.T) {
	w := newEntryWorld(t)
	r := NewRuntime()
	r.ScratchRoot = t.TempDir()
	r.ResolveGPUs = func(uuids []string) ([]string, error) {
		return []string{"/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0"}, nil
	}
	var policy sandbox.Policy
	r.Confine = func(ctx context.Context, p sandbox.Policy, dir, command string) (*exec.Cmd, error) {
		policy = p
		cmd := exec.CommandContext(ctx, "sh", "-c", command)
		cmd.Dir, cmd.Env = dir, p.Environment(os.Environ())
		return cmd, nil
	}
	leased := leases{"gpu:GPU-here": {"pid-1", time.Hour}}.held
	run := func(set capability.Set, held func(string) (string, time.Duration, error), command string) (Result, error) {
		policy = sandbox.Policy{}
		return r.Execute(Request{Tool: "run", Args: map[string]string{"command": command, "timeout": "30"}, PID: "pid-1",
			Mounts: w.mounts, CapabilitySet: set, LeaseHeld: held})
	}
	entry := filepath.Join(w.trusted, "bin", "python") + " -I -B " + w.trainrun + " --run-dir " + w.ws + "/runs/a"
	script := filepath.Join(w.ws, "eval.sh")
	if err := os.WriteFile(script, []byte(entry+"\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	gated := w.set()
	gated.GPURequiresLease = true
	for _, test := range []struct {
		name    string
		set     capability.Set
		held    func(string) (string, time.Duration, error)
		command string
		card    bool
		why     string
	}{
		{"the entry under a lease", gated, leased, entry, true, ""},
		{"the entry after cd, into tail, under a lease", gated, leased, "cd " + w.ws + " && " + entry + " 2>&1 | tail -5", true, ""},
		{"the entry without a lease", gated, leases{}.held, entry, false, "no live lease on gpu:GPU-here"},
		{"a lease held without the entry", gated, leased, "sh " + script, false, "the card is reachable only with trainrun as the run's command"},
		{"the entry wrapped in a shell", gated, leased, "bash " + script, false, "the card is reachable only with trainrun as the run's command"},
		{"arm A: the entry, no lease asked", w.set(), nil, entry, true, ""},
		{"arm A: anything else", w.set(), nil, "/bin/sh " + script, false, "the card is reachable only with trainrun as the run's command"},
	} {
		t.Run(test.name, func(t *testing.T) {
			result, err := run(test.set, test.held, test.command)
			if err != nil || result.Output["exit_code"] != "0" {
				t.Fatalf("not run: %v %+v", err, result)
			}
			if test.card {
				if len(policy.Devices) != 3 || policy.GPUWithheld != "" || result.Output["gpu"] != "" || result.Output["stdout"] != "GPU-here||" {
					t.Fatalf("the card was not granted: %+v %+v", policy, result.Output)
				}
				return
			}
			if len(policy.Devices) != 0 || len(policy.VisibleGPUs) != 0 || !strings.Contains(policy.GPUWithheld, test.why) {
				t.Fatalf("the card was not withheld: %+v", policy)
			}
			if got := result.Output["gpu"]; !strings.HasPrefix(got, "ran without the card: "+test.why) {
				t.Fatalf("gpu = %q", got)
			}
			if !strings.HasPrefix(result.Output["stdout"], "|"+test.why) {
				t.Fatalf("CUDA_VISIBLE_DEVICES|AOS_GPU_WITHHELD = %q", result.Output["stdout"])
			}
		})
	}
	unconfined := gated
	unconfined.UnconfinedRun = true
	if _, err := run(unconfined, leased, "sh "+script); !errors.Is(err, ErrGPUEntryRequired) || !strings.Contains(err.Error(), "cannot be kept off the card") {
		t.Fatalf("unconfined, not the entry: %v", err)
	}
	if result, err := run(unconfined, leased, entry); err != nil || result.Output["confinement"] != "unconfined (unconfined_run)" {
		t.Fatalf("unconfined, the entry: %v %+v", err, result)
	}
}
