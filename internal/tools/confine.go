package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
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

// gpuEntryMissing is why command may not have the cards under its process's
// gpu_entry, or "" (no entry, no card, or the entry's command). The command
// line is read with ParseCommandLine's allowlist grammar and must be one
// simple command, so what is matched is what the shell runs: no pipe, list,
// assignment, quote or expansion. capability.GPUEntry.Mismatch matches its words.
func gpuEntryMissing(req Request, command string) string {
	entry := req.CapabilitySet.GPUEntry
	if entry == nil || len(req.CapabilitySet.AllowGPU) == 0 {
		return ""
	}
	why := ""
	commands, err := ParseCommandLine(command)
	switch {
	case err != nil:
		why = "the command line has " + err.Error()
	case len(commands) != 1:
		why = fmt.Sprintf("the command line has %d commands, not one", len(commands))
	default:
		why = entry.Mismatch(commands[0].Words, req.Mounts)
	}
	if why == "" {
		return ""
	}
	return fmt.Sprintf("the card is reachable only with %s as the run's command (%s)", entry.Label(), why)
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

// runPolicy is what a confined run of req's process may touch: its read
// and write scopes within its mounts, its own scratch directory, network
// only with allow_network, the GPU only with allow_gpu, and never the
// protected paths.
func (r *Runtime) runPolicy(req Request) (sandbox.Policy, error) {
	read, write, readOnly := capability.RunScopes(req.CapabilitySet, req.Mounts)
	temp, err := r.scratchDir(req.PID)
	if err != nil {
		return sandbox.Policy{}, err
	}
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
		Temp:         temp,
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
