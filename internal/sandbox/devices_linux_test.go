//go:build linux

package sandbox_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"

	"aos/internal/sandbox"
)

// outsideDevices are character devices that are on no confined command's
// list. Those this process can open read-only unconfined are tried, so a
// refusal under the sandbox is Landlock's; only devices that are harmless
// to open are (never a watchdog, mem or a console). /dev/ptmx is on every
// Linux system.
//
// GPU nodes (/dev/nvidia*, /dev/dri/*) are never opened unconfined: an open
// reaches the driver, and on the node only the campaign card may be
// touched (Book, Ch 16). They are listed by path alone (Lstat reads the
// inode, not the device) and tried only confined, where Landlock refuses
// the open before the driver sees it. Nothing about a card but its path is
// read or printed.
func outsideDevices(t *testing.T) []string {
	t.Helper()
	var out []string
	gpu, _ := filepath.Glob("/dev/nvidia*")
	dri, _ := filepath.Glob("/dev/dri/*")
	for _, path := range append(gpu, dri...) {
		if info, err := os.Lstat(path); err == nil && info.Mode()&os.ModeCharDevice != 0 {
			out = append(out, path)
		}
	}
	for _, path := range []string{"/dev/kmsg", "/dev/ptmx", "/dev/pts/ptmx", "/dev/fuse", "/dev/net/tun"} {
		info, err := os.Lstat(path)
		if err != nil || info.Mode()&os.ModeCharDevice == 0 {
			continue
		}
		fd, err := syscall.Open(path, syscall.O_RDONLY|syscall.O_NONBLOCK|syscall.O_NOCTTY|syscall.O_CLOEXEC, 0)
		if err != nil {
			continue
		}
		syscall.Close(fd)
		out = append(out, path)
	}
	if len(out) == len(gpu)+len(dri) {
		t.Fatal("no character device outside the list could be opened unconfined (not even /dev/ptmx)")
	}
	return out
}

func confined(t *testing.T, p sandbox.Policy, dir, command string) (string, error) {
	t.Helper()
	cmd, err := sandbox.Command(context.Background(), p, dir, command)
	if err != nil {
		t.Fatal(err)
	}
	out, err := cmd.CombinedOutput()
	return string(out), err
}

// A confined command reaches only the named devices in /dev: a device
// outside the list cannot be opened even read-only, /dev itself cannot be
// listed, and the listed devices and the /proc-backed /dev/fd and
// /dev/stdin still work.
func TestDevIsNamedDevicesOnly(t *testing.T) {
	if err := sandbox.Available(); err != nil {
		t.Skip(err)
	}
	root := t.TempDir()
	ws, scratch := filepath.Join(root, "ws"), filepath.Join(root, "scratch")
	os.MkdirAll(ws, 0o755)
	os.MkdirAll(scratch, 0o755)
	policy := sandbox.Policy{Read: []string{ws}, Write: []string{ws}, Temp: scratch}
	for _, device := range outsideDevices(t) {
		out, err := confined(t, policy, ws, "exec 3< "+device+" && echo opened")
		if err == nil || strings.Contains(out, "opened") {
			t.Errorf("%s opened read-only: %q", device, out)
		} else if !strings.Contains(out, "ermission denied") {
			t.Errorf("%s refused, but not by permission: %q", device, out)
		}
	}
	if out, err := confined(t, policy, ws, "ls /dev"); err == nil {
		t.Errorf("/dev could be listed (%d entries; not printed, so no card is named)", len(strings.Fields(out)))
	}
	listed := strings.Join([]string{
		"exec 3< /dev/null 4<> /dev/urandom 5< /dev/random 6< /dev/zero 7> /dev/full",
		"head -c 4 /dev/urandom | od > /dev/null",
		"head -c 1 /dev/zero > /dev/null",
		"echo in | cat /dev/stdin > /dev/null",
		"cat /dev/fd/0 < /dev/null",
		"echo ok",
	}, " && ")
	if out, err := confined(t, policy, ws, listed); err != nil || !strings.Contains(out, "ok") {
		t.Errorf("the listed devices: %q %v", out, err)
	}
	// A policy's own device keeps read, write and ioctl.
	withDevice := policy
	withDevice.Devices = []string{"/dev/ptmx"}
	if out, err := confined(t, withDevice, ws, "exec 3<> /dev/ptmx && echo ok"); err != nil || !strings.Contains(out, "ok") {
		t.Errorf("a granted device: %q %v", out, err)
	}
}

// The commands the agents run still work with only the named devices:
// the shell, bash (process substitution goes through /dev/fd), python3,
// git, and go build, vet, test and gofmt. A tool missing here is logged,
// not skipped; the shell is always there. Go's telemetry mode file is set
// off, as the Ch 16 driver does in each trial's config dir: without it the
// go command tries to start its telemetry child with setsid, which the
// sandbox refuses (it says so on stderr; the build still succeeds).
func TestConfinedToolsWithNamedDevices(t *testing.T) {
	if err := sandbox.Available(); err != nil {
		t.Skip(err)
	}
	root := t.TempDir()
	ws, scratch := filepath.Join(root, "ws"), filepath.Join(root, "scratch")
	os.MkdirAll(ws, 0o755)
	os.MkdirAll(scratch, 0o755)
	policy := sandbox.Policy{Read: []string{ws}, Write: []string{ws}, Temp: scratch}
	// HOME is outside every grant: the tools must not need it.
	home := `HOME="$TMPDIR" XDG_CONFIG_HOME="$TMPDIR/config" `
	checks := []struct{ tool, command string }{
		{"sh", "echo a > /dev/null && true < /dev/null && echo ok"},
		{"bash", `bash -c 'cat <(echo ps) > /dev/null && read x <<< y && echo ok'`},
		{"python3", home + `python3 -I -c "import os, subprocess, tempfile; os.urandom(8); subprocess.run(['true'], stdin=subprocess.DEVNULL, check=True); tempfile.mkstemp(); print('ok')"`},
		{"git", home + "GIT_CONFIG_NOSYSTEM=1 sh -c 'git init -q r && cd r && echo a > f && git add f && git -c user.name=t -c user.email=t@example.invalid commit -qm m && git log --oneline > /dev/null && git status --short && echo ok'"},
		{"go", home + `GOPATH="$TMPDIR/gopath" GOFLAGS=-mod=mod GOPROXY=off GOTOOLCHAIN=local GOTELEMETRY=off sh -c '` +
			`mkdir -p "$XDG_CONFIG_HOME/go/telemetry" && printf off > "$XDG_CONFIG_HOME/go/telemetry/mode" && ` +
			`mkdir -p m && cd m && printf "module m\n\ngo 1.21\n" > go.mod && ` +
			`printf "package m\n\nfunc F() int { return 1 }\n" > m.go && ` +
			`printf "package m\n\nimport \"testing\"\n\nfunc TestF(t *testing.T) { if F() != 1 { t.Fatal() } }\n" > m_test.go && ` +
			`go build ./... && go vet ./... && go test -count=1 ./... && gofmt -w . && unformatted=$(gofmt -l .) && test -z "$unformatted" && echo ok'`},
	}
	for _, c := range checks {
		if _, err := exec.LookPath(c.tool); err != nil {
			t.Logf("%s: not installed here", c.tool)
			continue
		}
		out, err := confined(t, policy, ws, c.command)
		if err != nil || !strings.Contains(out, "ok") {
			t.Errorf("%s: %q %v", c.tool, out, err)
			continue
		}
		t.Logf("%s: ok", c.tool)
	}
}
