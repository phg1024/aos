// Package sandbox runs a shell command confined by the operating system to
// the paths and network a process's capabilities grant: sandbox-exec on
// macOS, Landlock on Linux. Where neither is available, or the policy is
// one the platform cannot express, Command fails with ErrUnavailable; the
// caller must refuse rather than run unconfined.
//
// What it does not cover: CPU, memory, process count and wall time (the
// caller's timeout bounds time); see the per-platform files for the rest.
package sandbox

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// ErrUnavailable means a command cannot be confined here as asked.
var ErrUnavailable = errors.New("no OS sandbox can confine run here")

// Policy is what a confined command may touch. Paths are absolute and
// already resolved (no symlinks); a path grants its whole subtree.
type Policy struct {
	// Read roots are readable, Write roots readable and writable.
	Read  []string
	Write []string
	// ReadOnly roots stay unwritable even inside a Write root.
	ReadOnly []string
	// Hidden roots (the state directory) are neither readable nor
	// writable, whatever else grants.
	Hidden []string
	// Network allows outbound and inbound connections and name lookups.
	Network bool
	// SharedMemory is capability.AllowSharedMemory: on Linux, /dev/shm read
	// and write only (the socket filter is unchanged); nothing on macOS, which
	// allows POSIX shared memory and semaphores to every run.
	SharedMemory bool
	// Devices are device files the command may open read-write and drive by
	// ioctl, on Linux. Any of them also makes /proc writable, which is what CUDA
	// needs and all Landlock can express: see restrict. macOS ignores them: Metal
	// is reachable from any confined command there. See ResolveGPUs.
	Devices []string
	// VisibleGPUs is what the command gets as CUDA_VISIBLE_DEVICES, so CUDA does
	// not stumble on a card it may not open. It is a convenience and no boundary:
	// the command can change it. Devices is the boundary.
	VisibleGPUs []string
	// GPUWithheld, when set, says why a command that could have had cards has
	// none (no lease on them): it gets CUDA_VISIBLE_DEVICES empty, so CUDA sees no
	// card, and the reason as AOS_GPU_WITHHELD.
	GPUWithheld string
	// GPUSecondsLeft, when set, is what is left of the command's GPU budget,
	// in whole seconds, given it as AOS_GPU_SECONDS_LEFT.
	GPUSecondsLeft string
	// Temp is a writable scratch directory for this process only; the
	// command gets it as TMPDIR, and toolchain caches are pointed there.
	Temp string
}

// SocketFilterArg makes any binary that links this package (aos itself) a
// filter-then-exec helper for a process that is confined by other means but
// lacks the socket filter:
//
//	aos __aos_socket_filter_exec [--devices PATH[,PATH...]] PROGRAM ARGS...
//
// installs the socket filter of a Policy with no grants but those Devices
// (filter.go), sets no_new_privs, and execs PROGRAM, which keeps the filter, as
// do its children. With no devices that is no socket() at all, only connected
// Unix pairs. With devices it is the filter of an allow_gpu run: seqpacket Unix
// sockets as well, which CUDA cannot start without, and still no stream Unix
// socket and no network. Each device must be a character device. The helper
// confines no file: the caller does that itself, before (Ch 14's gate applies
// Landlock, the card's device files included, to the child that runs it). It
// exists on Linux only; elsewhere it exits 126.
const SocketFilterArg = "__aos_socket_filter_exec"

// SocketFilterDevices is the helper's optional first argument, followed by a
// comma-separated list of device paths.
const SocketFilterDevices = "--devices"

// socketFilterPolicy reads the helper's arguments: the Policy whose socket
// filter it installs, and the program to exec with its arguments.
func socketFilterPolicy(args []string) (Policy, []string, error) {
	var p Policy
	if len(args) > 0 && args[0] == SocketFilterDevices {
		if len(args) < 2 || args[1] == "" {
			return p, nil, errors.New("--devices needs a comma-separated list of device paths")
		}
		for _, device := range strings.Split(args[1], ",") {
			if !filepath.IsAbs(device) {
				return p, nil, fmt.Errorf("device %q is not an absolute path", device)
			}
			p.Devices = append(p.Devices, device)
		}
		args = args[2:]
	}
	if len(args) == 0 {
		return p, nil, errors.New("no program")
	}
	return p, args, nil
}

// SharedMemoryDir is where Linux keeps POSIX shared memory and named
// semaphores; Policy.SharedMemory grants it.
const SharedMemoryDir = "/dev/shm"

// gpuInfoRoot is where the NVIDIA driver describes each card.
var gpuInfoRoot = "/proc/driver/nvidia/gpus"

// ResolveGPUs returns the device files for the NVIDIA cards named by UUID: each
// card's own /dev/nvidiaN, from the driver's description of it, plus the two every
// card shares and CUDA cannot start without. /dev/nvidiactl is the driver's control
// node. /dev/nvidia-uvm is its unified memory. uvm-tools, modeset and caps are for
// profilers, displays and MIG, and are left out. A UUID not on this machine is
// ErrUnavailable, so a run is refused rather than started on the wrong card or none.
//
// Another card's own node stays closed. The shared nodes do not stop at a card:
// Landlock grants a device file, not an ioctl on it, so a process may still see that
// other cards exist through the control node, and what more it can do there has not
// been measured.
//
// It reads every card's information file under /proc/driver/nvidia/gpus,
// as text, to find the requested UUIDs' minor numbers; it opens no device
// node and asks NVML nothing. On a shared machine only the requested card
// may be named (Book, Ch 16): nothing read about any other card may ever
// be logged, printed or put in an error. The errors name only the UUID
// that was requested.
func ResolveGPUs(uuids []string) ([]string, error) {
	return resolveGPUs(gpuInfoRoot, uuids)
}

func resolveGPUs(root string, uuids []string) ([]string, error) {
	minors := map[string]string{}
	cards, _ := filepath.Glob(filepath.Join(root, "*", "information"))
	for _, card := range cards {
		raw, err := os.ReadFile(card)
		if err != nil {
			continue
		}
		var uuid, minor string
		for _, line := range strings.Split(string(raw), "\n") {
			key, value, _ := strings.Cut(line, ":")
			switch strings.TrimSpace(key) {
			case "GPU UUID":
				uuid = strings.TrimSpace(value)
			case "Device Minor":
				minor = strings.TrimSpace(value)
			}
		}
		if uuid != "" && minor != "" {
			minors[uuid] = minor
		}
	}
	devices := []string{"/dev/nvidiactl", "/dev/nvidia-uvm"}
	for _, uuid := range uuids {
		minor, ok := minors[uuid]
		if !ok {
			return nil, fmt.Errorf("%w: allow_gpu names %q, which is not an NVIDIA card on this machine", ErrUnavailable, uuid)
		}
		devices = append(devices, "/dev/nvidia"+minor)
	}
	return devices, nil
}

// isModelKey reports whether an environment variable holds a model API key or
// names the file that holds one: the names the inference code reads, and AOS_KEY_*
// for keys kept beside them. A model's own commands must not have the key that pays
// for it, nor be pointed at its file. Nothing in a policy can name these back in. A
// profile's api_key_env can be any name, so aos-tui removes those from its own
// environment once it has read them.
func isModelKey(name string) bool {
	switch name {
	case "AOS_LLM_API_KEY", "AOS_VLLM_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY",
		"AOS_LLM_API_KEY_FILE", "ANTHROPIC_API_KEY_FILE", "OPENAI_API_KEY_FILE":
		return true
	}
	return strings.HasPrefix(name, "AOS_KEY_")
}

// Environment is the command's environment: the caller's, without model API keys,
// and with temporary and cache directories moved into the scratch directory, since
// the usual per-user ones are shared with other processes and not writable.
func (p Policy) Environment(base []string) []string {
	overrides := map[string]string{
		"TMPDIR":   p.Temp,
		"TMP":      p.Temp,
		"TEMP":     p.Temp,
		"GOCACHE":  filepath.Join(p.Temp, "go-build"),
		"GOTMPDIR": "",
		// xcrun caches tool lookups in the per-user temp dir otherwise, and
		// prints a misleading "error" when it cannot.
		"xcrun_db": filepath.Join(p.Temp, "xcrun_db"),
	}
	if len(p.VisibleGPUs) > 0 {
		overrides["CUDA_VISIBLE_DEVICES"] = strings.Join(p.VisibleGPUs, ",")
	}
	if p.GPUWithheld != "" {
		overrides["CUDA_VISIBLE_DEVICES"] = ""
		overrides["AOS_GPU_WITHHELD"] = p.GPUWithheld
	} else if p.GPUSecondsLeft != "" && len(p.VisibleGPUs) > 0 {
		overrides["AOS_GPU_SECONDS_LEFT"] = p.GPUSecondsLeft
	}
	var env []string
	for _, entry := range base {
		name, _, _ := strings.Cut(entry, "=")
		if _, replaced := overrides[name]; !replaced && !isModelKey(name) {
			env = append(env, entry)
		}
	}
	for name, value := range overrides {
		if value != "" {
			env = append(env, name+"="+value)
		}
	}
	if p.GPUWithheld != "" {
		env = append(env, "CUDA_VISIBLE_DEVICES=") // set and empty: no card, whatever the caller's said
	}
	return env
}

// ToolchainReadPaths are install prefixes of the commands on PATH (the
// parent of each .../bin), so a toolchain installed under the home
// directory, such as miniforge or a Go install, keeps working read-only,
// plus any extra paths in AOS_SANDBOX_READ (colon-separated). The home
// directory itself and anything above it are never included.
func ToolchainReadPaths() []string {
	home, _ := os.UserHomeDir()
	home = resolve(home)
	var out []string
	add := func(path string) {
		path = resolve(path)
		if path == "" || path == "/" || (home != "" && within(path, home)) {
			return
		}
		for _, existing := range out {
			if existing == path {
				return
			}
		}
		out = append(out, path)
	}
	for _, dir := range filepath.SplitList(os.Getenv("PATH")) {
		if !filepath.IsAbs(dir) {
			continue
		}
		if filepath.Base(dir) == "bin" {
			dir = filepath.Dir(dir)
		}
		add(dir)
	}
	for _, extra := range filepath.SplitList(os.Getenv("AOS_SANDBOX_READ")) {
		if filepath.IsAbs(extra) {
			add(extra)
		}
	}
	return out
}

func resolve(path string) string {
	if path == "" {
		return ""
	}
	if resolved, err := filepath.EvalSymlinks(path); err == nil {
		return resolved
	}
	return filepath.Clean(path)
}

// within reports whether target is base or inside it.
func within(base, target string) bool {
	rel, err := filepath.Rel(base, target)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, "../")
}

// overlaps reports whether either path contains the other.
func overlaps(a, b string) bool { return within(a, b) || within(b, a) }
