//go:build unix

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	goruntime "runtime"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/cmdgroup"
	"aos/internal/kernel"
	"aos/internal/profile"
	"aos/internal/runlog"
	"aos/internal/runtime"
	"aos/internal/statedir"
)

const cliHelperArgsEnv = "AOS_CLI_HELPER_ARGS"

// TestCLIHelperProcess is the aos binary: it runs main with the arguments
// in AOS_CLI_HELPER_ARGS, so a test can start aos run, reap and recover as
// processes of their own and kill one.
func TestCLIHelperProcess(t *testing.T) {
	raw := os.Getenv(cliHelperArgsEnv)
	if raw == "" {
		t.Skip("subprocess helper")
	}
	var args []string
	if err := json.Unmarshal([]byte(raw), &args); err != nil {
		t.Fatal(err)
	}
	os.Args = append([]string{"aos"}, args...)
	main()
}

// roleServer is a model endpoint that answers each agent from its own
// script, by a marker in its system prompt, and outlives the aos processes
// that call it. A step that hangs blocks until its caller is gone and
// says so on hung.
type roleServer struct {
	*httptest.Server
	mu      sync.Mutex
	calls   map[string]int
	bodies  map[string][]string
	scripts map[string]func(call int, body string) map[string]any
	hung    chan string
}

var hang = map[string]any{"hang": true}

func newRoleServer(t *testing.T, scripts map[string]func(int, string) map[string]any) *roleServer {
	s := &roleServer{calls: map[string]int{}, bodies: map[string][]string{}, scripts: scripts, hung: make(chan string, 4)}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		body := string(raw)
		role := ""
		for name := range s.scripts {
			if strings.Contains(body, "ROLE-"+name) {
				role = name
			}
		}
		if role == "" {
			http.NotFound(w, r)
			return
		}
		s.mu.Lock()
		s.calls[role]++
		call := s.calls[role]
		s.bodies[role] = append(s.bodies[role], body)
		s.mu.Unlock()
		action := s.scripts[role](call, body)
		if action["hang"] == true {
			s.hung <- role
			<-r.Context().Done()
			return
		}
		content, _ := json.Marshal(map[string]any{"action": action})
		json.NewEncoder(w).Encode(map[string]any{
			"choices": []map[string]any{{"message": map[string]any{"content": string(content)}}},
			"usage":   map[string]any{"prompt_tokens": 100, "completion_tokens": 10},
		})
	}))
	t.Cleanup(s.Close)
	return s
}

func (s *roleServer) body(role string, call int) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	if call > len(s.bodies[role]) {
		return ""
	}
	return s.bodies[role][call-1]
}

// aos starts the aos binary with args against server, with no key and no
// other backend settings of the test's environment.
func aos(server *roleServer, args ...string) *exec.Cmd {
	raw, _ := json.Marshal(args)
	cmd := exec.Command(os.Args[0], "-test.run=^TestCLIHelperProcess$", "-test.count=1")
	for _, entry := range os.Environ() {
		name, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(name, "AOS_") || name == "ANTHROPIC_API_KEY" {
			continue
		}
		cmd.Env = append(cmd.Env, entry)
	}
	cmd.Env = append(cmd.Env, cliHelperArgsEnv+"="+string(raw), "AOS_LLM_BASE_URL="+server.URL, "AOS_LLM_MODEL=scripted", "AOS_LLM_CONTEXT_WINDOW=131072")
	return cmd
}

// runAOS runs aos to its end and returns its exit code, stdout and stderr.
func runAOS(t *testing.T, server *roleServer, args ...string) (int, string, string) {
	t.Helper()
	cmd := aos(server, args...)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	err := cmd.Run()
	code := 0
	if exit, ok := err.(*exec.ExitError); ok {
		code = exit.ExitCode()
	} else if err != nil {
		t.Fatal(err)
	}
	return code, stdout.String(), stderr.String()
}

// startAndKill starts aos run on workflow and SIGKILLs it once role's
// script hangs.
func startAndKill(t *testing.T, server *roleServer, workflow, stateDir, role string) {
	t.Helper()
	cmd := aos(server, "run", "--workflow", workflow, "--state-dir", stateDir, "go")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	select {
	case err := <-exited:
		t.Fatalf("aos run ended before the hang: %v\n%s", err, stderr.String())
	case hung := <-server.hung:
		if hung != role {
			cmd.Process.Kill()
			t.Fatalf("%s hung, want %s", hung, role)
		}
	case <-time.After(60 * time.Second):
		cmd.Process.Kill()
		t.Fatalf("the run never reached the hang: %s", stderr.String())
	}
	if err := cmd.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	<-exited
}

// result is the JSON object aos prints.
func result(t *testing.T, stdout string) map[string]any {
	t.Helper()
	start, end := strings.Index(stdout, "{"), strings.LastIndex(stdout, "}")
	var out map[string]any
	if start < 0 || json.Unmarshal([]byte(stdout[start:end+1]), &out) != nil {
		t.Fatalf("no result in %q", stdout)
	}
	return out
}

func stateSnapshot(t *testing.T, dir string) string {
	t.Helper()
	var out strings.Builder
	filepath.Walk(dir, func(path string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			data, _ := os.ReadFile(path)
			out.WriteString(path + "\n" + string(data) + "\n")
		}
		return nil
	})
	return out.String()
}

func eventsOf(t *testing.T, k *kernel.Kernel, eventType string) []kernel.Event {
	t.Helper()
	all, err := k.Events()
	if err != nil {
		t.Fatal(err)
	}
	var out []kernel.Event
	for _, event := range all {
		if event.Type == eventType {
			out = append(out, event)
		}
	}
	return out
}

// aos run is SIGKILLed while its agent's command runs, after a step that
// wrote a file. recover refuses while the lock is held and before the run
// is reaped, both without changing anything; after aos reap it continues
// the run: the agent is told of the command the kill cut off, finishes,
// and the run ends with exit 0 and its records, as an uninterrupted run.
func TestKillReapRecoverEndToEnd(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	work, stateDir, workflow := filepath.Join(root, "work"), filepath.Join(root, "state"), filepath.Join(root, "workflow.json")
	os.MkdirAll(work, 0o755)
	spec := `{"name":"killed","entry_agent":"solo","agents":[
		{"id":"solo","system_prompt":"ROLE-solo. Write.","max_steps":8,"mounts":[{"name":"workspace","host_path":"` + work + `"}],
		 "capabilities":{"tools":["write_file","run"],"read_paths":["` + work + `"],"write_paths":["` + work + `"]}}]}`
	if err := os.WriteFile(workflow, []byte(spec), 0o644); err != nil {
		t.Fatal(err)
	}
	server := newRoleServer(t, map[string]func(int, string) map[string]any{
		"solo": func(call int, _ string) map[string]any {
			switch call {
			case 1:
				return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "write_file", "args": map[string]any{"path": filepath.Join(work, "one.txt"), "content": "1\n"}}}
			case 2:
				return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "run", "args": map[string]any{"command": "sleep 120", "timeout": "300"}}}
			case 3:
				return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "write_file", "args": map[string]any{"path": filepath.Join(work, "two.txt"), "content": "2\n"}}}
			}
			return map[string]any{"type": "exit", "exit_status": map[string]any{"code": 0, "reason": "written"}}
		},
	})
	cmd := aos(server, "run", "--workflow", workflow, "--state-dir", stateDir, "go")
	var runErr bytes.Buffer
	cmd.Stderr = &runErr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	// Killed once the command is running: its intent is on record.
	deadline := time.Now().Add(60 * time.Second)
	for {
		if _, err := os.Stat(filepath.Join(stateDir, "kernel", "processes.json")); err == nil {
			if k, err := kernel.New(filepath.Join(stateDir, "kernel")); err == nil && len(eventsOf(t, k, runtime.ToolStartedEvent)) == 2 {
				break
			}
		}
		select {
		case err := <-exited:
			t.Fatalf("aos run ended before its command: %v\n%s", err, runErr.String())
		default:
		}
		if time.Now().After(deadline) {
			cmd.Process.Kill()
			t.Fatal("the command never started")
		}
		time.Sleep(20 * time.Millisecond)
	}
	time.Sleep(100 * time.Millisecond)
	runner := strconv.Itoa(cmd.Process.Pid)
	cmd.Process.Kill()
	<-exited
	before := stateSnapshot(t, stateDir)

	// A live runner: refused. (This test stands in for it, and then puts
	// back the killed runner's note.)
	note, _ := os.ReadFile(statedir.LockPath(stateDir))
	release, err := statedir.Lock(stateDir)
	if err != nil {
		t.Fatal(err)
	}
	code, _, stderr := runAOS(t, server, "recover", "--workflow", workflow, stateDir)
	release()
	os.WriteFile(statedir.LockPath(stateDir), note, 0o644)
	if code != 1 || !strings.Contains(stderr, "refused, nothing changed") || !strings.Contains(stderr, "in use by another aos run") {
		t.Fatalf("under a live runner: %d %s", code, stderr)
	}
	// Not reaped, and its command still running: refused, naming aos reap.
	code, _, stderr = runAOS(t, server, "recover", "--workflow", workflow, stateDir)
	if code != 1 || !strings.Contains(stderr, "a run command of the dead runner is still running") || !strings.Contains(stderr, "aos reap "+stateDir) {
		t.Fatalf("before reap: %d %s", code, stderr)
	}
	if stateSnapshot(t, stateDir) != before {
		t.Fatal("a refusal changed the state directory")
	}

	if code, stdout, stderr := runAOS(t, server, "reap", stateDir); code != 0 || !strings.Contains(stdout, "reaped 2 orphaned processes") {
		t.Fatalf("reap: %d %s %s", code, stdout, stderr)
	}
	code, stdout, stderr := runAOS(t, server, "recover", "--workflow", workflow, stateDir)
	if code != 0 {
		t.Fatalf("recover: %d\n%s\n%s", code, stdout, stderr)
	}
	out := result(t, stdout)
	status, _ := out["exit_status"].(map[string]any)
	if status["code"] != 0.0 || out["recovered_from"] != "pid-000001" || out["entry_from"] != "pid-000002" {
		t.Fatalf("result %+v", out)
	}
	// The agent heard of the command before its next step.
	if next := server.body("solo", 3); !strings.Contains(next, "tool_interrupted name=run") {
		t.Fatalf("the recovered agent was not told of the cut-off command: %.400s", next)
	}
	for _, name := range []string{"one.txt", "two.txt"} {
		if _, err := os.Stat(filepath.Join(work, name)); err != nil {
			t.Error(err)
		}
	}
	k, _ := kernel.New(filepath.Join(stateDir, "kernel"))
	recovered := eventsOf(t, k, agentflow.RunRecoveredEvent)
	started := eventsOf(t, k, agentflow.RunStartedEvent)
	if len(recovered) != 1 || recovered[0].Data["run_started"] != started[0].ID || recovered[0].Data["previous_runner_pid"] != runner || recovered[0].Data["build_sha256"] == "" {
		t.Fatalf("run.recovered %+v", recovered)
	}
	newRoot, _ := k.Get(out["root_pid"].(string))
	if newRoot.ExitStatus == nil || newRoot.ExitStatus.Code != 0 || newRoot.Metadata["resumed_from"] != "pid-000001" {
		t.Fatalf("new root %+v", newRoot)
	}
	trace, _ := os.ReadFile(runlog.Path(stateDir, runlog.TraceFile))
	if strings.Count(string(trace), `"kind":"recovered"`) != 2 {
		t.Fatalf("trace has %d recovered lines", strings.Count(string(trace), `"kind":"recovered"`))
	}
	// inspect tells of the recovery; replay refuses the run, naming it.
	if code, stdout, _ := runAOS(t, server, "inspect", stateDir); code != 0 || !strings.Contains(stdout, "continued by aos recover") || !strings.Contains(stdout, "root "+newRoot.PID+" after pid-000001") {
		t.Fatalf("inspect: %d %s", code, stdout)
	}
	if code, stdout, stderr := runAOS(t, server, "replay", stateDir); code == 0 || !strings.Contains(stdout+stderr, "continued by aos recover") {
		t.Fatalf("replay: %d %s %s", code, stdout, stderr)
	}
	// profile takes the roots as one round, to the recovered root's exit.
	records, err := profile.Load(profile.Inputs{StateDir: stateDir})
	if err != nil {
		t.Fatal(err)
	}
	round, err := profile.Build(records)
	if err != nil {
		t.Fatal(err)
	}
	if round.Root != "pid-000001" || !round.End.Equal(newRoot.UpdatedAt) || !strings.Contains(strings.Join(round.Notes, "\n"), "continued by aos recover") || strings.Contains(strings.Join(round.Notes, "\n"), "no parent in the round") {
		t.Fatalf("profile round root %s end %s (new root ended %s), notes %q", round.Root, round.End, newRoot.UpdatedAt, round.Notes)
	}
	// Recovered once is recovered for good.
	if code, _, stderr := runAOS(t, server, "recover", "--workflow", workflow, stateDir); code != 1 || !strings.Contains(stderr, "run has ended") {
		t.Fatalf("second recover: %d %s", code, stderr)
	}
}

// A fan-out run is killed while its worker works: the worker's step that
// wrote in its copy is checkpointed, its next step hangs. After reap and
// recover the supervisor goes on from its checkpoint and spawns the worker
// again; the assignment gets its second attempt in a new copy, whose
// patch is recorded, and the run ends well.
func TestKillReapRecoverReattemptsAWorkersAssignment(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	tree, workers, stateDir, workflow := filepath.Join(root, "tree"), filepath.Join(root, "workers"), filepath.Join(root, "state"), filepath.Join(root, "workflow.json")
	os.MkdirAll(filepath.Join(tree, "a"), 0o755)
	os.WriteFile(filepath.Join(tree, "a", "x.txt"), []byte("x0\n"), 0o644)
	spec := `{"name":"fanout","entry_agent":"supervisor","agents":[
		{"id":"supervisor","system_prompt":"ROLE-supervisor. Supervise.","allowed_agents":["worker"],"max_steps":10,
		 "mounts":[{"name":"tree","host_path":"` + tree + `"}],
		 "capabilities":{"tools":["spawn_agent"],"read_paths":["` + tree + `"]},
		 "delegable":{"tools":["write_file","read_file"],"read_paths":["` + tree + `"],"write_paths":["` + filepath.Join(tree, "a") + `"]}},
		{"id":"worker","system_prompt":"ROLE-worker. Work.","max_steps":5,"capabilities":{"tools":["write_file","read_file"]}}],
		"workers":{"agent":"worker","copy_from":"` + tree + `","root":"` + workers + `"},
		"integration":{"tree":"` + tree + `","build":"true","check":"true","timeout_seconds":30,
		 "mounts":[{"name":"tree","host_path":"` + tree + `"}],"capabilities":{"tools":["run"],"read_paths":["` + tree + `"],"write_paths":["` + tree + `"]}}}`
	if err := os.WriteFile(workflow, []byte(spec), 0o644); err != nil {
		t.Fatal(err)
	}
	workspace := regexp.MustCompile(`private copy of the tree at (\S+) \(assignment`)
	spawn := map[string]any{"type": "tool", "tool_call": map[string]any{"name": "spawn_agent", "args": map[string]any{"agent_id": "worker", "goal": "migrate a", "write_paths": "a", "assignment": "a"}}}
	server := newRoleServer(t, map[string]func(int, string) map[string]any{
		"supervisor": func(call int, _ string) map[string]any {
			switch call {
			case 1:
				return map[string]any{"type": "message", "message": "planning the fan-out"}
			case 2, 3:
				return spawn
			}
			return map[string]any{"type": "exit", "exit_status": map[string]any{"code": 0, "reason": "assignment done"}}
		},
		"worker": func(call int, body string) map[string]any {
			switch call {
			case 2:
				return hang
			case 1, 3:
				copyDir := ""
				if m := workspace.FindStringSubmatch(body); m != nil {
					copyDir = m[1]
				}
				return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "write_file", "args": map[string]any{"path": filepath.Join(copyDir, "a", "x.txt"), "content": "x1\n"}}}
			}
			return map[string]any{"type": "exit", "exit_status": map[string]any{"code": 0, "reason": "migrated"}}
		},
	})
	startAndKill(t, server, workflow, stateDir, "worker")
	if code, stdout, stderr := runAOS(t, server, "reap", stateDir); code != 0 || !strings.Contains(stdout, "reaped 3 orphaned processes") {
		t.Fatalf("reap: %d %s %s", code, stdout, stderr)
	}
	code, stdout, stderr := runAOS(t, server, "recover", "--workflow", workflow, stateDir)
	if code != 0 {
		t.Fatalf("recover: %d\n%s\n%s", code, stdout, stderr)
	}
	out := result(t, stdout)
	if status, _ := out["exit_status"].(map[string]any); status["code"] != 0.0 {
		t.Fatalf("result %+v", out)
	}

	k, _ := kernel.New(filepath.Join(stateDir, "kernel"))
	store, _ := artifact.New(filepath.Join(stateDir, "artifacts"))
	processes, _ := k.Processes()
	attempts := map[string]kernel.Process{}
	for _, process := range processes {
		if process.Metadata["agent_id"] == "worker" {
			attempts[process.Metadata[agentflow.AttemptMetadata]] = process
		}
	}
	first, second := attempts["1"], attempts["2"]
	if len(attempts) != 2 {
		trace, _ := os.ReadFile(runlog.Path(stateDir, runlog.TraceFile))
		t.Logf("trace:\n%s", trace)
	}
	if first.ExitStatus == nil || first.ExitStatus.Reason != statedir.OrphanReason || second.ExitStatus == nil || second.ExitStatus.Code != 0 || len(attempts) != 2 {
		t.Fatalf("worker attempts %+v", attempts)
	}
	if first.Metadata[agentflow.WorkspaceMetadata] == second.Metadata[agentflow.WorkspaceMetadata] {
		t.Fatal("the second attempt reused the killed one's copy")
	}
	// The new attempt's worker is the recovered supervisor's.
	supervisor, _ := k.Get(second.ParentPID)
	if supervisor.Metadata["resumed_from"] == "" || supervisor.ParentPID != out["root_pid"] {
		t.Fatalf("second attempt's supervisor %+v", supervisor)
	}
	records, _ := store.List()
	patches := map[string]string{}
	for _, record := range records {
		if record.Type == agentflow.PatchArtifact {
			patches[record.Metadata["attempt"]] = record.ProducerPID
		}
	}
	if len(patches) != 1 || patches["2"] != second.PID {
		t.Fatalf("patches %v: only the finished attempt has one", patches)
	}
}

// commandRecords reads the run command groups on record in stateDir.
func commandRecords(t *testing.T, stateDir string) []cmdgroup.Record {
	t.Helper()
	records, err := cmdgroup.List(cmdgroup.Dir(stateDir))
	if err != nil {
		t.Fatal(err)
	}
	return records
}

func groupMembers(t *testing.T, rec cmdgroup.Record) []int {
	t.Helper()
	table, err := cmdgroup.Table()
	if err != nil {
		t.Fatal(err)
	}
	members, _ := cmdgroup.Members(rec, table)
	return members
}

// aos run is SIGKILLed while its agent's command runs, a command that
// started a child of its own. What the runner left running is the
// runtime's to stop: on Linux the command's first process dies with its
// runner (Pdeathsig), and the child goes on in the group; recover refuses
// while it runs, changing nothing; aos reap kills the group, after checking
// it is the one on record, and says so in the agent's reaped exit; and
// recover then continues the run with nothing of the old command left, so
// two runners never share the workspace. A record whose pid was reused by
// another process is dropped without a signal.
func TestKillLeavesNoCommandRunningBesideTheRecoveredRun(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	work, stateDir, workflow := filepath.Join(root, "work"), filepath.Join(root, "state"), filepath.Join(root, "workflow.json")
	os.MkdirAll(work, 0o755)
	spec := `{"name":"long","entry_agent":"solo","agents":[
		{"id":"solo","system_prompt":"ROLE-solo. Run.","max_steps":8,"mounts":[{"name":"workspace","host_path":"` + work + `"}],
		 "capabilities":{"tools":["write_file","run"],"read_paths":["` + work + `"],"write_paths":["` + work + `"]}}]}`
	if err := os.WriteFile(workflow, []byte(spec), 0o644); err != nil {
		t.Fatal(err)
	}
	server := newRoleServer(t, map[string]func(int, string) map[string]any{
		"solo": func(call int, _ string) map[string]any {
			switch call {
			case 1:
				return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "write_file", "args": map[string]any{"path": filepath.Join(work, "one.txt"), "content": "1\n"}}}
			case 2:
				return map[string]any{"type": "tool", "tool_call": map[string]any{"name": "run", "args": map[string]any{"command": "sleep 300 & sleep 301; wait", "timeout": "600"}}}
			}
			return map[string]any{"type": "exit", "exit_status": map[string]any{"code": 0, "reason": "done"}}
		},
	})
	cmd := aos(server, "run", "--workflow", workflow, "--state-dir", stateDir, "go")
	var runErr bytes.Buffer
	cmd.Stderr = &runErr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()
	var rec cmdgroup.Record
	deadline := time.Now().Add(60 * time.Second)
	for {
		if _, err := os.Stat(cmdgroup.Dir(stateDir)); err == nil {
			if records := commandRecords(t, stateDir); len(records) == 1 && len(groupMembers(t, records[0])) >= 3 {
				rec = records[0]
				break
			}
		}
		select {
		case err := <-exited:
			t.Fatalf("aos run ended before its command: %v\n%s", err, runErr.String())
		default:
		}
		if time.Now().After(deadline) {
			cmd.Process.Kill()
			t.Fatal("the command never started")
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Cleanup(func() { syscall.Kill(-rec.PGID, syscall.SIGKILL) })
	if rec.Owner != "pid-000002" || rec.Runner != cmd.Process.Pid || !strings.Contains(rec.Command, "sleep 301") {
		t.Fatalf("record %+v (runner %d)", rec, cmd.Process.Pid)
	}
	cmd.Process.Kill()
	<-exited
	if goruntime.GOOS == "linux" {
		// Pdeathsig: the group's first process went with its runner.
		deadline := time.Now().Add(5 * time.Second)
		for syscall.Kill(rec.PGID, 0) == nil {
			if time.Now().After(deadline) {
				t.Fatal("the command's first process outlived its runner")
			}
			time.Sleep(20 * time.Millisecond)
		}
	}
	left := groupMembers(t, rec)
	if len(left) == 0 {
		t.Fatal("nothing of the command was left running: the test shows nothing")
	}

	// recover refuses while the group runs, and changes nothing.
	before := stateSnapshot(t, stateDir)
	code, _, stderr := runAOS(t, server, "recover", "--workflow", workflow, stateDir)
	if code != 1 || !strings.Contains(stderr, "a run command of the dead runner is still running") ||
		!strings.Contains(stderr, "process group "+strconv.Itoa(rec.PGID)) || !strings.Contains(stderr, "aos reap "+stateDir) {
		t.Fatalf("recover with the command running: %d %s", code, stderr)
	}
	if stateSnapshot(t, stateDir) != before {
		t.Fatal("the refusal changed the state directory")
	}

	// A record whose pid now belongs to another process (a reused pid):
	// reap drops it and signals nothing.
	other := exec.Command("sleep", "60")
	if err := other.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { other.Process.Kill(); other.Wait() })
	stale, err := cmdgroup.Identify(other.Process.Pid, "pid-000002", "an older command")
	if err != nil {
		t.Fatal(err)
	}
	stale.StartTime -= 10
	if _, err := cmdgroup.Write(cmdgroup.Dir(stateDir), stale); err != nil {
		t.Fatal(err)
	}

	code, stdout, stderr := runAOS(t, server, "reap", stateDir)
	want := fmt.Sprintf("killed run command group %d (%d processes): ", rec.PGID, len(left))
	if code != 0 || !strings.Contains(stdout, want) || !strings.Contains(stdout, "reaped 2 orphaned processes") || strings.Contains(stdout, "an older command") {
		t.Fatalf("reap: %d %s %s (want %q)", code, stdout, stderr, want)
	}
	if m := groupMembers(t, rec); len(m) != 0 {
		t.Fatalf("reap left %v running", m)
	}
	for _, pid := range left {
		if syscall.Kill(pid, 0) == nil {
			t.Fatalf("process %d of the group still runs", pid)
		}
	}
	if syscall.Kill(other.Process.Pid, 0) != nil {
		t.Fatal("reap signalled a process whose pid only matched an old record")
	}
	if records := commandRecords(t, stateDir); len(records) != 0 {
		t.Fatalf("records left after reap: %+v", records)
	}
	k, _ := kernel.New(filepath.Join(stateDir, "kernel"))
	agent, _ := k.Get("pid-000002")
	if agent.ExitStatus == nil || agent.ExitStatus.Reason != statedir.OrphanReason || !strings.Contains(agent.ExitStatus.Stopped, want) {
		t.Fatalf("the agent's reaped exit %+v", agent.ExitStatus)
	}
	stoppedEvent := false
	for _, event := range eventsOf(t, k, "process.exited") {
		if event.ProcessID == "pid-000002" && strings.Contains(event.Data["stopped"], want) {
			stoppedEvent = true
		}
	}
	if !stoppedEvent {
		t.Fatal("no process.exited event says what reap stopped")
	}

	code, stdout, stderr = runAOS(t, server, "recover", "--workflow", workflow, stateDir)
	if code != 0 {
		t.Fatalf("recover: %d\n%s\n%s", code, stdout, stderr)
	}
	if status, _ := result(t, stdout)["exit_status"].(map[string]any); status["code"] != 0.0 {
		t.Fatalf("recovered run: %s", stdout)
	}
	if records := commandRecords(t, stateDir); len(records) != 0 {
		t.Fatalf("records left after the run: %+v", records)
	}
}
