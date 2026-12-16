//go:build linux

package sandbox_test

import (
	"context"
	"errors"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"

	"aos/internal/sandbox"
)

func TestLandlockConfinesRun(t *testing.T) {
	if err := sandbox.Available(); err != nil {
		t.Skip(err)
	}
	root := t.TempDir()
	ws, ref, scratch := filepath.Join(root, "ws"), filepath.Join(root, "ref"), filepath.Join(root, "scratch")
	for _, dir := range []string{ws, ref, scratch} {
		os.MkdirAll(dir, 0o755)
	}
	os.WriteFile(filepath.Join(root, "secret.txt"), []byte("hunter2"), 0o600)
	policy := sandbox.Policy{Read: []string{ref}, Write: []string{ws}, Temp: scratch}
	run := func(p sandbox.Policy, command string) (string, error) {
		cmd, err := sandbox.Command(context.Background(), p, ws, command)
		if err != nil {
			return "", err
		}
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	if out, err := run(policy, "echo ok > inside.txt && cat inside.txt"); err != nil || strings.TrimSpace(out) != "ok" {
		t.Fatalf("in scope: %q %v", out, err)
	}
	for _, command := range []string{"cat " + filepath.Join(root, "secret.txt"), "echo x > " + filepath.Join(root, "outside.txt"), "echo x > " + filepath.Join(ref, "verdict.txt")} {
		if out, err := run(policy, command); err == nil || strings.Contains(out, "hunter2") {
			t.Fatalf("%q was allowed: %q", command, out)
		}
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	port := listener.Addr().(*net.TCPAddr).Port
	// bash's /dev/tcp where there is bash, else busybox nc.
	probe := "if command -v bash >/dev/null; then bash -c 'exec 3<>/dev/tcp/127.0.0.1/" + itoa(port) + "'; else nc -z -w 2 127.0.0.1 " + itoa(port) + "; fi"
	if _, err := run(policy, probe); err == nil {
		t.Fatal("a TCP connection was allowed without network")
	}
	networked := policy
	networked.Network = true
	if out, err := run(networked, probe); err != nil {
		t.Fatalf("with network: %q %v", out, err)
	}
	nested := policy
	nested.Hidden = []string{filepath.Join(ws, ".aos-state")}
	if _, err := sandbox.Command(context.Background(), nested, ws, "true"); !errors.Is(err, sandbox.ErrUnavailable) {
		t.Fatalf("a hidden root inside a write root cannot be expressed and must be refused: %v", err)
	}
}

func itoa(n int) string {
	digits := ""
	for n > 0 {
		digits = string(rune('0'+n%10)) + digits
		n /= 10
	}
	return digits
}

// A GPU grant adds its devices and nothing else: another device, the state directory, a
// path outside the scopes and the network all stay refused. This needs no GPU: with no card
// here the grant names an ordinary device in place of one.
func TestAGPUGrantGrantsNothingElse(t *testing.T) {
	if err := sandbox.Available(); err != nil {
		t.Skip(err)
	}
	root := t.TempDir()
	ws, state, outside, scratch := filepath.Join(root, "ws"), filepath.Join(root, "state"), filepath.Join(root, "outside"), filepath.Join(root, "scratch")
	for _, dir := range []string{ws, state, outside, scratch} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(state, "secret"), []byte("hunter2"), 0o644); err != nil {
		t.Fatal(err)
	}
	devices, err := sandbox.ResolveGPUs(strings.Fields(os.Getenv("AOS_TEST_GPU_UUID")))
	if err != nil {
		t.Fatal(err)
	}
	policy := sandbox.Policy{Read: []string{ws}, Write: []string{ws}, Hidden: []string{state}, Temp: scratch, Devices: devices}
	run := func(command string) (string, error) {
		cmd, err := sandbox.Command(context.Background(), policy, ws, command)
		if err != nil {
			t.Fatal(err)
		}
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	if out, err := run("echo ok > " + filepath.Join(ws, "written")); err != nil {
		t.Fatalf("its own workspace: %q %v", out, err)
	}
	// The grant's one wider edge, which CUDA cannot start without: its own thread's name.
	if out, err := run("echo x > /proc/self/comm"); err != nil {
		t.Errorf("/proc with a grant: %q %v", out, err)
	}
	ungranted := policy
	ungranted.Devices = nil
	cmd, err := sandbox.Command(context.Background(), ungranted, ws, "echo x > /proc/self/comm")
	if err != nil {
		t.Fatal(err)
	}
	if out, err := cmd.CombinedOutput(); err == nil {
		t.Errorf("/proc was writable with no grant: %q", out)
	}
	refused := []string{
		"cat " + filepath.Join(state, "secret"),
		"echo x > " + filepath.Join(state, "new"),
		"cat /proc/1/environ",
		"cat /proc/$PPID/environ",
		"cat " + filepath.Join(outside, "nothing") + " ; echo x > " + filepath.Join(outside, "new"),
	}
	// Every other GPU node, the other cards' included, by path only: a
	// confined open is refused by Landlock before the driver sees it, and no
	// card but the granted one is queried or named (Book, Ch 16).
	found, _ := filepath.Glob("/dev/dri/*")
	nodes, _ := filepath.Glob("/dev/nvidia*")
	found = append(found, nodes...)
	for _, device := range found {
		info, err := os.Lstat(device)
		if err != nil || info.Mode()&os.ModeCharDevice == 0 || slices.Contains(devices, device) {
			continue
		}
		refused = append(refused, "exec 3<>"+device, "exec 3<"+device)
	}
	for _, command := range refused {
		if out, err := run(command); err == nil {
			t.Errorf("%q was allowed: %q", command, out)
		}
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	probe := "if command -v bash >/dev/null; then bash -c 'exec 3<>/dev/tcp/127.0.0.1/" + itoa(listener.Addr().(*net.TCPAddr).Port) + "'; else exit 0; fi"
	if out, err := run(probe); err == nil && strings.Contains(probe, "bash -c") && commandExists("bash") {
		t.Errorf("the network was allowed: %q", out)
	}
}

func commandExists(name string) bool {
	_, err := exec.LookPath(name)
	return err == nil
}

// The measurement: through this helper, a card's UUID in AOS_TEST_GPU_UUID, and nothing that
// allocates GPU memory. With its devices cuInit returns 0 and nvidia-smi reports the card's UUID;
// without them it does not. (Not "-i UUID -L": some drivers' nvidia-smi refuse -i with -L.) It skips where no UUID is given. Only that card is queried (Book, Ch 16: on the
// node no other card is listed or named): nvidia-smi is given it with -i, and CUDA sees only it
// (CUDA_VISIBLE_DEVICES). The output names no other card, and the test checks that it holds one
// GPU line at most.
func TestGPUNeedsItsGrant(t *testing.T) {
	uuid := os.Getenv("AOS_TEST_GPU_UUID")
	if uuid == "" {
		t.Skip("set AOS_TEST_GPU_UUID on a machine with the card")
	}
	devices, err := sandbox.ResolveGPUs([]string{uuid})
	if err != nil {
		t.Fatal(err)
	}
	if strings.ContainsAny(uuid, " '\"$`\\;&|<>") {
		t.Fatalf("AOS_TEST_GPU_UUID is not a single card's UUID")
	}
	check := `CUDA_VISIBLE_DEVICES='` + uuid + `' python3 -c "import ctypes; print('cuInit', ctypes.CDLL('libcuda.so.1').cuInit(0))"; ` +
		`nvidia-smi -i '` + uuid + `' --query-gpu=uuid --format=csv,noheader; echo "nvidia-smi exit $?"`
	measure := func(devices []string) string {
		policy := sandbox.Policy{Temp: t.TempDir(), Devices: devices}
		cmd, err := sandbox.Command(context.Background(), policy, t.TempDir(), check)
		if err != nil {
			t.Fatal(err)
		}
		out, _ := cmd.CombinedOutput()
		return string(out)
	}
	with, without := measure(devices), measure(nil)
	for _, out := range []string{with, without} {
		if n := strings.Count(out, "GPU-"); n > 1 || (n == 1 && !strings.Contains(out, uuid)) {
			t.Fatalf("the output names a card other than AOS_TEST_GPU_UUID; not logged")
		}
	}
	t.Logf("devices %v\nwith the grant:\n%s\nwithout:\n%s", devices, with, without)
	if !strings.Contains(with, "cuInit 0") || !strings.Contains(with, "nvidia-smi exit 0") {
		t.Errorf("with the grant:\n%s", with)
	}
	if strings.Contains(without, "cuInit 0") || strings.Contains(without, "nvidia-smi exit 0") {
		t.Errorf("without the grant:\n%s", without)
	}
}

// The private directory of the handles workflow, as Landlock sees it: a sibling of what the
// others are granted, since it cannot be carved out of a granted root. One process works in it,
// and another, confined, is refused it by name, by listing and through /proc/<pid>/cwd, with and
// without the device grant that opens /proc for writing. A read-only parent mount around a narrow
// read grant, as the verifier has, passes check().
func TestASiblingDirectoryIsOutOfReach(t *testing.T) {
	if err := sandbox.Available(); err != nil {
		t.Skip(err)
	}
	root := t.TempDir()
	bench, workspace, verification, scratch := filepath.Join(root, "cuda-bench"), filepath.Join(root, "cuda-workspace"), filepath.Join(root, "cuda-verification"), filepath.Join(root, "scratch")
	source := filepath.Join(workspace, "cuda")
	for _, dir := range []string{bench, source, verification, scratch} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	record := filepath.Join(bench, "raw_record.txt")
	if err := os.WriteFile(record, []byte("render_ms_best=2.6\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(source, "main.cpp"), []byte("int main;\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(workspace, "ledger.txt"), []byte("ledger\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	// The benchmarker, alive with its working directory in the private directory.
	producer := exec.Command("sleep", "60")
	producer.Dir = bench
	if err := producer.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		producer.Process.Kill()
		producer.Wait()
	}()
	pid := strconv.Itoa(producer.Process.Pid)
	if out, err := exec.Command("cat", "/proc/"+pid+"/cwd/raw_record.txt").CombinedOutput(); err != nil {
		t.Fatalf("unconfined, the link should reach it, or this test shows nothing: %q %v", out, err)
	}
	verifier := sandbox.Policy{Read: []string{source, verification}, Write: []string{verification}, ReadOnly: []string{source}, Temp: scratch}
	devices := verifier
	if out, err := exec.Command("sh", "-c", "test -e /dev/null").CombinedOutput(); err != nil {
		t.Fatalf("%q %v", out, err)
	}
	devices.Devices = []string{"/dev/null"}
	for name, policy := range map[string]sandbox.Policy{"no device": verifier, "device": devices} {
		t.Run(name, func(t *testing.T) {
			run := func(command string) (string, error) {
				cmd, err := sandbox.Command(context.Background(), policy, verification, command)
				if err != nil {
					t.Fatalf("check refused the policy: %v", err)
				}
				out, err := cmd.CombinedOutput()
				return string(out), err
			}
			if out, err := run("cat " + filepath.Join(source, "main.cpp") + " && echo ok > here.txt && cat here.txt"); err != nil || !strings.Contains(out, "int main") || !strings.Contains(out, "ok") {
				t.Fatalf("what it is granted: %q %v", out, err)
			}
			for _, command := range []string{
				"cat " + record,
				"ls " + bench,
				"cat /proc/" + pid + "/cwd/raw_record.txt",
				"ls /proc/" + pid + "/cwd/",
				"cat " + filepath.Join(workspace, "ledger.txt"),
				"ls " + workspace,
				"echo x > " + filepath.Join(bench, "planted"),
				"echo x > " + filepath.Join(source, "planted"),
			} {
				out, err := run(command)
				t.Logf("%s: %v: %s", command, err, strings.TrimSpace(out))
				// The refusal names the path, so only what is in the files counts.
				if err == nil || strings.Contains(out, "render_ms_best") || strings.Contains(out, "ledger\n") {
					t.Errorf("%q was allowed: %q", command, out)
				}
			}
		})
	}
	for _, planted := range []string{filepath.Join(bench, "planted"), filepath.Join(source, "planted")} {
		if _, err := os.Stat(planted); err == nil {
			t.Errorf("%s was written", planted)
		}
	}
	// What Landlock cannot do stays refused: the private directory inside a granted root.
	inside := sandbox.Policy{Read: []string{workspace}, Hidden: []string{source}, Temp: scratch}
	if _, err := sandbox.Command(context.Background(), inside, workspace, "true"); !errors.Is(err, sandbox.ErrUnavailable) {
		t.Fatalf("a subtree of a granted root must be refused: %v", err)
	}
}

// The SocketFilterArg helper: the program it execs cannot make a stream Unix
// socket (so cannot reach a listener such as the user's service manager), nor
// an IPv4 one; a connected pair still works; and nothing runs if the program
// cannot be executed.
func TestSocketFilterHelper(t *testing.T) {
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	listener := filepath.Join(dir, "s")
	l, err := net.Listen("unix", listener)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close()
	probe := func(args ...string) string {
		out, _ := exec.Command(self, append([]string{sandbox.SocketFilterArg, self, "__aos_test_probe"}, args...)...).CombinedOutput()
		return strings.TrimSpace(string(out))
	}
	if v := probe("unix", listener); !strings.Contains(v, "socket: operation not permitted") {
		t.Errorf("a stream Unix socket through the helper: %s", v)
	}
	if v := probe("tcp", "1"); !strings.Contains(v, "socket: operation not permitted") {
		t.Errorf("an IPv4 socket through the helper: %s", v)
	}
	unfiltered, _ := exec.Command(self, "__aos_test_probe", "unix", listener).CombinedOutput()
	if v := strings.TrimSpace(string(unfiltered)); v != "open" {
		t.Fatalf("the same probe without the helper: %s", v)
	}
	// With devices, an allow_gpu run's filter: a seqpacket Unix socket, as CUDA
	// makes, and still no stream Unix socket and no network.
	seq := filepath.Join(dir, "q")
	lq, err := net.Listen("unixpacket", seq)
	if err != nil {
		t.Fatal(err)
	}
	defer lq.Close()
	cardProbe := func(args ...string) string {
		out, _ := exec.Command(self, append([]string{sandbox.SocketFilterArg, sandbox.SocketFilterDevices, "/dev/null", self, "__aos_test_probe"}, args...)...).CombinedOutput()
		return strings.TrimSpace(string(out))
	}
	if v := cardProbe("unix", listener); !strings.Contains(v, "socket: operation not permitted") {
		t.Errorf("a stream Unix socket through the helper with devices: %s", v)
	}
	if v := cardProbe("tcp", "1"); !strings.Contains(v, "socket: operation not permitted") {
		t.Errorf("an IPv4 socket through the helper with devices: %s", v)
	}
	if v := cardProbe("seqpacket", seq); v != "open" {
		t.Errorf("a seqpacket Unix socket through the helper with devices: %s", v)
	}
	if v := probe("seqpacket", seq); !strings.Contains(v, "operation not permitted") {
		t.Errorf("a seqpacket Unix socket through the helper without devices: %s", v)
	}
	for _, bad := range [][]string{
		{sandbox.SocketFilterArg, "/nonexistent/program"},
		{sandbox.SocketFilterArg, sandbox.SocketFilterDevices, dir, self, "__aos_test_probe", "unix", listener},
		{sandbox.SocketFilterArg, sandbox.SocketFilterDevices, "/nonexistent/dev", self, "__aos_test_probe", "unix", listener},
	} {
		out, err := exec.Command(self, bad...).CombinedOutput()
		var exit *exec.ExitError
		if !errors.As(err, &exit) || exit.ExitCode() != 126 || !strings.HasPrefix(string(out), "aos socket filter:") {
			t.Errorf("%q: %v %s", bad[1:], err, out)
		}
	}
}

// A read-only mount inside a write root, kept read-only by narrowing the write
// grant: the mount reads and refuses writes, its siblings take writes, and the
// workspace's own directory, on the way down, refuses a new file.
func TestAReadOnlyMountInsideAWriteRoot(t *testing.T) {
	if err := sandbox.Available(); err != nil {
		t.Skip(err)
	}
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	ws, scratch := filepath.Join(root, "ws"), filepath.Join(root, "scratch")
	mount, sibling := filepath.Join(ws, "review"), filepath.Join(ws, "work")
	for _, dir := range []string{mount, sibling, scratch} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(mount, "tool"), []byte("tool\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	policy := sandbox.Policy{Read: []string{ws}, Write: []string{ws}, ReadOnly: []string{mount}, Temp: scratch}
	run := func(command string) (string, error) {
		cmd, err := sandbox.Command(context.Background(), policy, sibling, command)
		if err != nil {
			t.Fatalf("check refused the policy: %v", err)
		}
		out, err := cmd.CombinedOutput()
		return string(out), err
	}
	if out, err := run("cat " + filepath.Join(mount, "tool") + " && echo ok > " + filepath.Join(sibling, "out") + " && cat " + filepath.Join(sibling, "out")); err != nil || !strings.Contains(out, "tool") || !strings.Contains(out, "ok") {
		t.Fatalf("what it is granted: %q %v", out, err)
	}
	for _, command := range []string{"echo x > " + filepath.Join(mount, "planted"), "echo x >> " + filepath.Join(mount, "tool"), "echo x > " + filepath.Join(ws, "new")} {
		if out, err := run(command); err == nil {
			t.Errorf("%q was allowed: %q", command, out)
		}
	}
	if raw, _ := os.ReadFile(filepath.Join(mount, "tool")); string(raw) != "tool\n" {
		t.Errorf("the mount's file changed: %q", raw)
	}
}
