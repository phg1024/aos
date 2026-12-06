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
		Script: w.trainrun, Flags: []string{"-I", "-B"}}
	return w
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
		{"cd first", "cd " + w.ws + " && " + py + " -I -B " + tr + args, "the command line has 2 commands, not one"},
		{"a pipe", py + " -I -B " + tr + args + " | tail -5", "the command line has 2 commands, not one"},
		{"in the background", py + " -I -B " + tr + args + " &", "the command line has & "},
		{"an assignment before it", "LD_PRELOAD=" + w.ws + "/x.so " + py + " -I -B " + tr + args, "is not an absolute path"},
		{"a variable", py + " -I -B " + tr + " --run-dir $HOME", "the command line has $"},
		{"a substitution", py + " -I -B " + tr + " --run-dir `id`", "the command line has backticks"},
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
