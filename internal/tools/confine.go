package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"aos/internal/capability"
	"aos/internal/sandbox"
)

// runCommand builds the command for run: confined by the OS sandbox to the
// process's scopes, or, only for a process granted unconfined_run, a plain
// shell. It names which in confinement.
func (r *Runtime) runCommand(ctx context.Context, req Request, command string) (*exec.Cmd, string, error) {
	dir := mountRoot(req.Mounts)
	if req.CapabilitySet.UnconfinedRun {
		cmd := exec.CommandContext(ctx, "sh", "-c", command)
		cmd.Dir = dir
		return cmd, "unconfined (unconfined_run)", nil
	}
	policy, err := r.runPolicy(req)
	if errors.Is(err, sandbox.ErrUnavailable) {
		return nil, "", fmt.Errorf("%w: %v", ErrRunUnconfined, err)
	}
	if err != nil {
		return nil, "", err
	}
	confine := r.Confine
	if confine == nil {
		confine = sandbox.Command
	}
	cmd, err := confine(ctx, policy, dir, command)
	if err != nil {
		if errors.Is(err, sandbox.ErrUnavailable) {
			return nil, "", fmt.Errorf("%w: %v", ErrRunUnconfined, err)
		}
		return nil, "", err
	}
	return cmd, "sandbox", nil
}

// ErrGPULeaseRequired means run was refused: its process's set has
// gpu_requires_lease and unconfined_run, and it does not hold a lease on every
// card for as long as the run may take. A confined run is never refused for
// that: it runs without the card (gpuLeaseMissing).
var ErrGPULeaseRequired = errors.New("run refused: gpu_requires_lease needs a lease on each allowed GPU")

// ErrGPUEntryRequired means run was refused: its process's set has gpu_entry
// and unconfined_run, and the command is not the entry's. A confined run is
// never refused for that: it runs without the card (gpuEntryMissing).
var ErrGPUEntryRequired = errors.New("run refused: gpu_entry")

// ErrGPUBudgetSpent means run was refused: its process answers to a GPU-seconds
// budget with nothing left, and it has unconfined_run. A confined run is never
// refused for that: it runs without the card (gpuBudgetSpent).
var ErrGPUBudgetSpent = errors.New("run refused: the GPU budget is spent")

// GPUBudget is the tightest GPU-seconds budget a run's process answers to: how
// many seconds are left of it, its limit and whose it is.
type GPUBudget struct {
	Left  float64
	Limit int
	Owner string
}

// GPUSecondsLeftEnv names, in the environment of a run that has the card under
// a GPU budget, the whole seconds left of it when the run started. It is
// advice: aos clamps the run to it whatever the command does with it.
const GPUSecondsLeftEnv = "AOS_GPU_SECONDS_LEFT"

// gpuBudgetSpent is why a run may not have its GPUs because its GPU budget is
// spent, or "": less than a second is left.
func gpuBudgetSpent(req Request) string {
	if req.GPUBudget == nil || len(req.CapabilitySet.AllowGPU) == 0 || req.GPUBudget.Left >= 1 {
		return ""
	}
	return fmt.Sprintf("the GPU budget of %s is spent: %d of %ds used", req.GPUBudget.Owner, req.GPUBudget.Limit-int(max(req.GPUBudget.Left, 0)), req.GPUBudget.Limit)
}

// gpuEntryMissing is why command may not have the cards under its process's
// gpu_entry, or "" (no entry, no card, or a line that runs the entry). The
// line is read with ParseCommandLine's allowlist grammar, plus parameter
// expansions ($NAME, $?) inside words: no quotes, ${...}, $(...), backticks,
// subshells or background jobs. Exactly one of its simple commands must be
// the entry's (capability.GPUEntry.Mismatch, with no expansion in the
// interpreter, its options or the script), and each other one must start no
// program but a filter (gpuEntryHelper): the shell runs the whole line with
// the card, so it runs nothing else that could use it. The agents' own
// trainrun calls were like these:
//
//	cd <dir> && <entry> ... 2>&1 | tail -40
//	cd <dir>; W=$PWD; <entry> ... $W/runs/r4 ... > $W/runs/r4.log 2>&1; echo EXIT=$?; tail -c 600 $W/runs/r4.log
func gpuEntryMissing(req Request, command string) string {
	entry := req.CapabilitySet.GPUEntry
	if entry == nil || len(req.CapabilitySet.AllowGPU) == 0 {
		return ""
	}
	why := gpuEntryLine(*entry, command, req.Mounts, os.Getenv("PATH"), gpuRunEnvironment())
	if why == "" {
		return ""
	}
	return fmt.Sprintf("the card is reachable only with %s as the run's command (%s)", entry.Label(), why)
}

// gpuEntryLine is why command is not a line that runs entry, or "".
func gpuEntryLine(entry capability.GPUEntry, command string, mounts []capability.Mount, path string, env map[string]bool) string {
	commands, err := parseCommandLine(command, true)
	if err != nil {
		return "the command line has " + err.Error()
	}
	var others []SimpleCommand
	for _, simple := range commands {
		helper, why := gpuEntryHelper(entry, simple.Words, mounts, path, env)
		if why != "" {
			return why
		}
		if !helper {
			others = append(others, simple)
		}
	}
	switch {
	case len(others) == 0:
		return "nothing on the command line runs it"
	case len(others) > 1:
		return fmt.Sprintf("the command line has %d commands that are not cd, echo, an assignment or a filter %v, not one",
			len(others), entry.Filters)
	}
	words := others[0].Words
	// The interpreter, its options and the script, as the shell will run them: no expansion.
	for i, w := range words {
		if strings.Contains(w, "$") {
			return fmt.Sprintf("the word %s has an expansion: the interpreter, its options and the script are written out", w)
		}
		if i > 0 && !strings.HasPrefix(w, "-") {
			break
		}
	}
	return entry.Mismatch(words, mounts)
}

// gpuEntryHelper says whether words, one simple command of a gpu_entry line,
// is a command beside the entry: cd, echo, an assignment to a variable not in
// the run's environment, or one of the entry's filters. A command that is
// none of those is not a helper (it may be the entry); why is a refusal of
// one that looks like a helper but may not stand beside it.
func gpuEntryHelper(entry capability.GPUEntry, words []string, mounts []capability.Mount, path string, env map[string]bool) (helper bool, why string) {
	switch words[0] {
	case "cd", "echo": // shell builtins: no program starts
		return true, ""
	}
	if strings.Contains(words[0], "=") {
		for _, w := range words {
			if name, _, ok := strings.Cut(w, "="); !ok || !shellName(name) {
				return false, fmt.Sprintf("%s follows an assignment: a command with assignments before it", w)
			}
		}
		for _, w := range words {
			if name, _, _ := strings.Cut(w, "="); env[name] || name == "IFS" {
				return false, fmt.Sprintf("the assignment %s changes %s, which the run's programs read from the environment", w, name)
			}
		}
		return true, "" // shell variables, never exported: export is not a helper
	}
	if strings.Contains(words[0], "$") {
		return false, fmt.Sprintf("the command %s is an expansion", words[0])
	}
	if !slices.ContainsFunc(entry.Filters, func(f string) bool { return filepath.Base(f) == filepath.Base(words[0]) }) {
		return false, ""
	}
	if why := entry.FilterMismatch(words[0], path, mounts); why != "" {
		return false, why
	}
	return true, ""
}

// shellName is whether name is a shell variable name.
func shellName(name string) bool {
	for i := 0; i < len(name); i++ {
		c := name[i]
		if !(c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || i > 0 && c >= '0' && c <= '9') {
			return false
		}
	}
	return name != ""
}

// gpuRunEnvironment is the names a run's environment may hold: aos's own and
// every name the sandbox sets (sandbox.Policy.Environment). A line assigning
// to one of them would change it for the programs after it, the entry's
// interpreter among them.
func gpuRunEnvironment() map[string]bool {
	names := map[string]bool{}
	probe := sandbox.Policy{Temp: "/", VisibleGPUs: []string{"0"}, GPUWithheld: "-"}
	for _, entry := range append(os.Environ(), probe.Environment(os.Environ())...) {
		name, _, _ := strings.Cut(entry, "=")
		names[name] = true
	}
	for _, name := range []string{"TMPDIR", "TMP", "TEMP", "GOCACHE", "GOTMPDIR", "xcrun_db", "CUDA_VISIBLE_DEVICES", GPUWithheldEnv, GPUSecondsLeftEnv,
		"PATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "HOME", "ENV", "CDPATH"} {
		names[name] = true
	}
	return names
}

// GPUWithheldEnv names, in the environment of a run that went without the card,
// why: a tool that needs the card (Ch 14's trainrun) can say so when it fails.
const GPUWithheldEnv = "AOS_GPU_WITHHELD"

// GPUResource is the lease resource that stands for the card with this UUID.
func GPUResource(uuid string) string {
	return "gpu:" + uuid
}

// gpuLeaseMissing is why a run that may take timeout may not have its GPUs, or
// "". Only a set with GPURequiresLease and AllowGPU is gated: such a run has the
// cards only if, for each card in AllowGPU, its own process holds a live lease on
// GPUResource with at least timeout left, so the lease outlasts the run. The lease
// gates the device, not the run: a confined run without it goes ahead without the
// cards (no device file, no CUDA_VISIBLE_DEVICES, the socket filter of a run with
// no devices), so a copy or a listing needs no lease.
func gpuLeaseMissing(req Request, timeout time.Duration) string {
	if !req.CapabilitySet.GPURequiresLease || len(req.CapabilitySet.AllowGPU) == 0 {
		return ""
	}
	for _, uuid := range req.CapabilitySet.AllowGPU {
		resource := GPUResource(uuid)
		if req.LeaseHeld == nil {
			return fmt.Sprintf("no live lease on %s: no lease manager can say who holds it", resource)
		}
		owner, left, err := req.LeaseHeld(resource)
		switch {
		case err != nil:
			return fmt.Sprintf("no live lease on %s: reading the lease failed: %v", resource, err)
		case owner == "":
			return fmt.Sprintf("no live lease on %s: this process holds none; for a run on the card, acquire_lease it first, with a ttl longer than the run's timeout of %s", resource, timeout)
		case owner != req.PID:
			return fmt.Sprintf("no live lease on %s: it is held by %s, not this process; wait for its release, then acquire_lease it", resource, owner)
		case left < timeout:
			return fmt.Sprintf("no live lease on %s for this run: this process's lease has %s left, less than the run's timeout of %s; acquire_lease it again with a longer ttl, or shorten the timeout", resource, left.Round(time.Second), timeout)
		}
	}
	return ""
}

// CheckRun says whether a run by req's process could start here, without
// running one: nil if it could be confined (or the process has unconfined_run),
// else ErrRunUnconfined wrapping why, as the run itself would be refused. The
// sandbox's checks are made with the command built and never started; no
// scratch directory is made.
func (r *Runtime) CheckRun(ctx context.Context, req Request) error {
	if req.CapabilitySet.UnconfinedRun {
		return nil
	}
	policy, err := r.policyFor(req, filepath.Join(os.TempDir(), "aos-run-check"))
	if err == nil {
		confine := r.Confine
		if confine == nil {
			confine = sandbox.Command
		}
		_, err = confine(ctx, policy, mountRoot(req.Mounts), "true")
	}
	if errors.Is(err, sandbox.ErrUnavailable) {
		return fmt.Errorf("%w: %v", ErrRunUnconfined, err)
	}
	return err
}

// runPolicy is what a confined run of req's process may touch: its read
// and write scopes within its mounts, its own scratch directory, network
// only with allow_network, the GPU only with allow_gpu, and never the
// protected paths.
func (r *Runtime) runPolicy(req Request) (sandbox.Policy, error) {
	temp, err := r.scratchDir(req.PID)
	if err != nil {
		return sandbox.Policy{}, err
	}
	return r.policyFor(req, temp)
}

// policyFor is runPolicy with temp as the scratch directory.
func (r *Runtime) policyFor(req Request, temp string) (sandbox.Policy, error) {
	read, write, readOnly := capability.RunScopes(req.CapabilitySet, req.Mounts)
	var err error
	var devices []string
	if len(req.CapabilitySet.AllowGPU) > 0 {
		resolve := r.ResolveGPUs
		if resolve == nil {
			resolve = sandbox.ResolveGPUs
		}
		if devices, err = resolve(req.CapabilitySet.AllowGPU); err != nil {
			return sandbox.Policy{}, err
		}
	}
	var hidden []string
	for _, path := range r.Protected {
		hidden = append(hidden, capability.ResolvePath(path))
	}
	return sandbox.Policy{
		Read:         read,
		Write:        write,
		ReadOnly:     readOnly,
		Hidden:       hidden,
		Network:      req.CapabilitySet.AllowNetwork,
		SharedMemory: req.CapabilitySet.AllowSharedMemory,
		Devices:      devices,
		VisibleGPUs:  req.CapabilitySet.AllowGPU,
		GPUWithheld:  req.gpuWithheld,
		GPUSecondsLeft: func() string {
			if req.GPUBudget == nil || len(req.CapabilitySet.AllowGPU) == 0 {
				return ""
			}
			return strconv.Itoa(int(req.GPUBudget.Left))
		}(),
		Temp: temp,
	}, nil
}

// Scratch is ScratchRoot as it stands: empty until a run has made it.
func (r *Runtime) Scratch() string {
	r.scratchMu.Lock()
	defer r.scratchMu.Unlock()
	return r.ScratchRoot
}

// scratchName is pid's directory name under the scratch root.
func scratchName(pid string) string {
	name := strings.Map(func(c rune) rune {
		if c == '/' || c == '\\' || c == '.' || c == 0 {
			return '_'
		}
		return c
	}, pid)
	if name == "" {
		name = "anonymous"
	}
	return name
}

// scratchDir is pid's own writable directory for run, kept across its
// calls (so build caches stay warm) and shared with no other process.
func (r *Runtime) scratchDir(pid string) (string, error) {
	r.scratchMu.Lock()
	defer r.scratchMu.Unlock()
	if r.ScratchRoot == "" {
		root, err := os.MkdirTemp("", "aos-scratch-")
		if err != nil {
			return "", err
		}
		r.ScratchRoot = root
	}
	dir := filepath.Join(r.ScratchRoot, scratchName(pid))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", err
	}
	return capability.ResolvePath(dir), nil
}
