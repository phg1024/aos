//go:build unix

package agentflow_test

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/sandbox"
	"aos/internal/statedir"
	"aos/internal/tools"
)

// errDie stands for the runner's death: a backend that panics with it
// stops the run where it is, leaving its processes running, as SIGKILL
// would.
var errDie = errors.New("runner killed")

// recoverFixture is a state directory and a script shared by every engine
// on it, as a model endpoint outlives the runners that call it.
type recoverFixture struct {
	dir, work string
	mu        sync.Mutex
	calls     map[string]int
	script    map[string]func(call int, p kernel.Process) runtime.GenerateAction
	// confine, when set, is the engines' run sandbox.
	confine func(context.Context, sandbox.Policy, string, string) (*exec.Cmd, error)
}

func newRecoverFixture(t *testing.T) *recoverFixture {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	f := &recoverFixture{dir: filepath.Join(dir, "state"), work: filepath.Join(dir, "work"), calls: map[string]int{}}
	if err := os.MkdirAll(f.work, 0o755); err != nil {
		t.Fatal(err)
	}
	return f
}

// die is the script's mark for the call during which the runner dies.
var die = runtime.GenerateAction{Type: "die"}

func (f *recoverFixture) BackendFor(agent agentflow.AgentSpec, _ agentflow.WorkflowSpec) (runtime.Backend, error) {
	return recoverBackend{f: f, agent: agent.ID}, nil
}

type recoverBackend struct {
	f     *recoverFixture
	agent string
}

func (b recoverBackend) Generate(_ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	b.f.mu.Lock()
	b.f.calls[b.agent]++
	call := b.f.calls[b.agent]
	b.f.mu.Unlock()
	action := b.f.script[b.agent](call, request.Process)
	if action.Type == "die" {
		panic(errDie)
	}
	return runtime.GenerateResult{Action: action}, nil
}

// engine is a new engine on the fixture's state directory, as a new aos
// process opens it.
func (f *recoverFixture) engine(t *testing.T) *agentflow.Engine {
	t.Helper()
	k, err := kernel.New(filepath.Join(f.dir, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := artifact.New(filepath.Join(f.dir, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	rt := tools.NewRuntime()
	if f.confine != nil {
		rt.Confine = f.confine
	}
	return &agentflow.Engine{Kernel: k, Artifacts: store, Tools: rt, Factory: f, Budget: capability.Budget{Tokens: 100000}, Sleep: func(context.Context, time.Duration) {}}
}

// soloSpec is one agent that writes into the fixture's work directory.
func (f *recoverFixture) soloSpec(maxSteps, maxRunSteps int) agentflow.WorkflowSpec {
	return agentflow.WorkflowSpec{
		Name: "solo", EntryAgent: "solo", MaxRunSteps: maxRunSteps,
		Agents: []agentflow.AgentSpec{{ID: "solo", SystemPrompt: "Write.", MaxSteps: maxSteps,
			Mounts:       []capability.Mount{{Name: "workspace", HostPath: f.work}},
			Capabilities: capability.Set{ReadPaths: []string{f.work}, WritePaths: []string{f.work}, Tools: []string{"write_file"}}}},
	}
}

func (f *recoverFixture) write(name string) runtime.GenerateAction {
	return asyncTool("write_file", map[string]string{"path": filepath.Join(f.work, name), "content": name + "\n"})
}

// runUntilDeath runs spec until the script's die, and fails if it ends
// otherwise.
func (f *recoverFixture) runUntilDeath(t *testing.T, run func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != errDie {
			t.Fatalf("the runner did not die: %v", r)
		}
	}()
	run()
}

func (f *recoverFixture) startAndDie(t *testing.T, spec agentflow.WorkflowSpec) {
	t.Helper()
	f.runUntilDeath(t, func() {
		summary, err := f.engine(t).Run(context.Background(), spec, agentflow.RunRequest{Goal: "write"})
		t.Errorf("the run ended: %+v, %v", summary.ExitStatus, err)
	})
}

func (f *recoverFixture) reap(t *testing.T) []string {
	t.Helper()
	reaped, err := statedir.Reap(f.dir)
	if err != nil {
		t.Fatal(err)
	}
	return reaped
}

// recover plans and recovers the run with a new engine.
func (f *recoverFixture) recover(t *testing.T, e *agentflow.Engine, spec agentflow.WorkflowSpec) (agentflow.RunSummary, error) {
	t.Helper()
	plan, err := agentflow.PlanRecovery(e.Kernel, e.Artifacts, spec)
	if err != nil {
		return agentflow.RunSummary{}, err
	}
	e.Budget = plan.Settings.Budget
	return e.Recover(context.Background(), spec, plan)
}

// snapshot hashes every file of the state directory, to show a refusal
// changed nothing.
func (f *recoverFixture) snapshot(t *testing.T) string {
	t.Helper()
	digest := sha256.New()
	err := filepath.WalkDir(f.dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		fmt.Fprintf(digest, "%s %d\n", path, len(data))
		digest.Write(data)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return fmt.Sprintf("%x", digest.Sum(nil))
}

func recoverEvents(t *testing.T, k *kernel.Kernel, eventType string) []kernel.Event {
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

// A run whose runner died after the agent's first step is reaped, then
// recovered: a new root supersedes the reaped one with run.recovered, the
// entry agent goes on under it from its checkpoint, told of the call the
// death cut off, and the run ends with its summary and root exit as a run
// that never died.
func TestRecoverContinuesAReapedRun(t *testing.T) {
	f := newRecoverFixture(t)
	f.script = map[string]func(int, kernel.Process) runtime.GenerateAction{
		"solo": func(call int, _ kernel.Process) runtime.GenerateAction {
			switch call {
			case 1:
				return f.write("one.txt")
			case 2:
				return die
			case 3:
				return f.write("two.txt")
			}
			return asyncExit(0, "written")
		},
	}
	spec := f.soloSpec(10, 0)
	f.startAndDie(t, spec)
	if reaped := f.reap(t); len(reaped) != 2 {
		t.Fatalf("reaped %v", reaped)
	}
	e := f.engine(t)
	var traces []agentflow.TraceEvent
	e.Trace = func(event agentflow.TraceEvent) { traces = append(traces, event) }
	e.RunRecord = map[string]string{"build_version": "test"}
	summary, err := f.recover(t, e, spec)
	if err != nil {
		t.Fatal(err)
	}
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", summary.ExitStatus)
	}
	k := e.Kernel
	oldRoot, _ := k.Get("pid-000001")
	newRoot, _ := k.Get(summary.RootPID)
	if oldRoot.SupersededBy != newRoot.PID || newRoot.Metadata["resumed_from"] != oldRoot.PID || newRoot.State != kernel.StateExited || newRoot.ExitStatus.Code != 0 {
		t.Fatalf("old root %+v, new root %+v", oldRoot, newRoot)
	}
	recovered := recoverEvents(t, k, agentflow.RunRecoveredEvent)
	started := recoverEvents(t, k, agentflow.RunStartedEvent)
	if len(started) != 1 || len(recovered) != 1 {
		t.Fatalf("run.started %d, run.recovered %d", len(started), len(recovered))
	}
	data := recovered[0].Data
	if recovered[0].ProcessID != newRoot.PID || data["predecessor"] != oldRoot.PID || data["run_started"] != started[0].ID || data["entry_pid"] != "pid-000002" || data["entry_checkpoint"] == "" || data["used_steps"] != "1" || data["build_version"] != "test" {
		t.Fatalf("run.recovered %+v", recovered[0])
	}
	entry, _ := k.Get(summary.EntryPID)
	if entry.ParentPID != newRoot.PID || entry.Metadata["resumed_from"] != "pid-000002" || entry.ExitStatus.Code != 0 {
		t.Fatalf("entry %+v", entry)
	}
	for _, name := range []string{"one.txt", "two.txt"} {
		if _, err := os.Stat(filepath.Join(f.work, name)); err != nil {
			t.Error(err)
		}
	}
	// One trace line for the run, one for its entry agent.
	var kinds []string
	for _, event := range traces {
		if event.Kind == agentflow.RecoveredTrace {
			kinds = append(kinds, event.PID)
		}
	}
	if strings.Join(kinds, ",") != newRoot.PID+","+entry.PID {
		t.Fatalf("recovered traces %v", kinds)
	}
	// The summary is the run's, under the new root.
	summaries := 0
	records, _ := e.Artifacts.List()
	for _, record := range records {
		if record.Type == "workflow_summary" {
			summaries++
			if record.ProducerPID != newRoot.PID {
				t.Fatalf("summary by %s", record.ProducerPID)
			}
		}
	}
	if summaries != 1 {
		t.Fatalf("%d summaries", summaries)
	}
	// Done is done: a second recover finds the run ended.
	if _, err := f.recover(t, f.engine(t), spec); !errors.Is(err, agentflow.ErrRunEnded) {
		t.Fatalf("second recover: %v", err)
	}
}

// What the run used carries over: the agent's step limit, as any Recover,
// and the run's step pool. A run whose budget is spent is refused.
func TestRecoverDoesNotResetTheBudgets(t *testing.T) {
	f := newRecoverFixture(t)
	f.script = map[string]func(int, kernel.Process) runtime.GenerateAction{
		"solo": func(call int, _ kernel.Process) runtime.GenerateAction {
			if call == 3 {
				return die
			}
			return f.write(fmt.Sprintf("%d.txt", call))
		},
	}
	// The run's pool has 4 steps; two are used before the death.
	spec := f.soloSpec(10, 4)
	f.startAndDie(t, spec)
	f.reap(t)
	e := f.engine(t)
	summary, err := f.recover(t, e, spec)
	if err != nil {
		t.Fatal(err)
	}
	entry, _ := e.Kernel.Get(summary.EntryPID)
	if !strings.Contains(entry.ExitStatus.Reason, "run step limit") {
		t.Fatalf("entry exit %+v", entry.ExitStatus)
	}
	usage, _ := agentflow.ProcessUsage(e.Artifacts)
	if usage[entry.PID].Steps != 4 {
		t.Fatalf("steps %d, want the pool's 4", usage[entry.PID].Steps)
	}

	// Tokens the ledger counted past the checkpoint (a call the death cut
	// off) count too: here they spend the run's budget, and recover
	// refuses, changing nothing.
	g := newRecoverFixture(t)
	g.script = map[string]func(int, kernel.Process) runtime.GenerateAction{
		"solo": func(call int, _ kernel.Process) runtime.GenerateAction {
			if call == 2 {
				return die
			}
			return g.write(fmt.Sprintf("%d.txt", call))
		},
	}
	spec = g.soloSpec(10, 0)
	g.startAndDie(t, spec)
	g.reap(t)
	before := g.snapshot(t)
	e = g.engine(t)
	plan, err := agentflow.PlanRecovery(e.Kernel, e.Artifacts, spec)
	if err != nil {
		t.Fatal(err)
	}
	e.Budget = plan.Settings.Budget
	plan.RaiseTokens(plan.Settings.Budget.Tokens)
	if _, err := e.Recover(context.Background(), spec, plan); !errors.Is(err, agentflow.ErrNotContinuable) || !strings.Contains(err.Error(), "token budget of run spent: 100000 of 100000") {
		t.Fatalf("spent: %v", err)
	}
	if g.snapshot(t) != before {
		t.Fatal("a refusal changed the state directory")
	}
}

// A run that died again during its recovery is reaped and recovered
// again: the root chain grows, and the steps of every attempt count.
func TestRecoverAgainAfterASecondDeath(t *testing.T) {
	f := newRecoverFixture(t)
	f.script = map[string]func(int, kernel.Process) runtime.GenerateAction{
		"solo": func(call int, _ kernel.Process) runtime.GenerateAction {
			switch call {
			case 2, 4:
				return die
			case 5:
				return asyncExit(0, "written")
			}
			return f.write(fmt.Sprintf("%d.txt", call))
		},
	}
	spec := f.soloSpec(10, 0)
	f.startAndDie(t, spec)
	f.reap(t)
	f.runUntilDeath(t, func() { f.recover(t, f.engine(t), spec) })
	f.reap(t)
	e := f.engine(t)
	summary, err := f.recover(t, e, spec)
	if err != nil || summary.ExitStatus.Code != 0 {
		t.Fatalf("third attempt: %+v %v", summary.ExitStatus, err)
	}
	recovered := recoverEvents(t, e.Kernel, agentflow.RunRecoveredEvent)
	if len(recovered) != 2 || recovered[1].Data["used_steps"] != "2" || len(strings.Split(recovered[1].Data["roots"], ",")) != 2 {
		t.Fatalf("run.recovered %+v", recovered)
	}
	usage, _ := agentflow.ProcessUsage(e.Artifacts)
	if usage[summary.EntryPID].Steps != 3 {
		t.Fatalf("steps %d", usage[summary.EntryPID].Steps)
	}
}

// Each refusal leaves the state directory as it was.
func TestRecoverRefusals(t *testing.T) {
	writeThenDie := func(f *recoverFixture) map[string]func(int, kernel.Process) runtime.GenerateAction {
		return map[string]func(int, kernel.Process) runtime.GenerateAction{
			"solo": func(call int, _ kernel.Process) runtime.GenerateAction {
				if call == 1 {
					return f.write("one.txt")
				}
				if call == 2 {
					return die
				}
				return asyncExit(0, "done")
			},
		}
	}
	cases := []struct {
		name  string
		setup func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine)
		want  error
		says  string
	}{
		{"empty state directory", func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine) {
			return f.soloSpec(10, 0), f.engine(t)
		}, agentflow.ErrNoRun, "no workflow root"},
		{"not reaped", func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine) {
			f.script = writeThenDie(f)
			spec := f.soloSpec(10, 0)
			f.startAndDie(t, spec)
			return spec, f.engine(t)
		}, agentflow.ErrNotReaped, "run aos reap"},
		{"ended", func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine) {
			f.script = map[string]func(int, kernel.Process) runtime.GenerateAction{"solo": func(int, kernel.Process) runtime.GenerateAction { return asyncExit(0, "done") }}
			spec := f.soloSpec(10, 0)
			if _, err := f.engine(t).Run(context.Background(), spec, agentflow.RunRequest{Goal: "write"}); err != nil {
				t.Fatal(err)
			}
			return spec, f.engine(t)
		}, agentflow.ErrRunEnded, "exited 0 (workflow completed)"},
		{"changed workflow", func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine) {
			f.script = writeThenDie(f)
			spec := f.soloSpec(10, 0)
			f.startAndDie(t, spec)
			f.reap(t)
			spec.Agents[0].SystemPrompt = "Write better."
			return spec, f.engine(t)
		}, agentflow.ErrRunChanged, "agent solo"},
		{"changed record", func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine) {
			f.script = writeThenDie(f)
			spec := f.soloSpec(10, 0)
			f.startAndDie(t, spec)
			f.reap(t)
			e := f.engine(t)
			e.NoPeerFraming = true
			return spec, e
		}, agentflow.ErrRunChanged, agentflow.PeerFramingField + " none"},
		{"no checkpoint", func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine) {
			f.script = map[string]func(int, kernel.Process) runtime.GenerateAction{"solo": func(int, kernel.Process) runtime.GenerateAction { return die }}
			spec := f.soloSpec(10, 0)
			f.startAndDie(t, spec)
			f.reap(t)
			return spec, f.engine(t)
		}, agentflow.ErrNotContinuable, "no checkpoint"},
		{"unconfinable run", func(t *testing.T, f *recoverFixture) (agentflow.WorkflowSpec, *agentflow.Engine) {
			f.script = writeThenDie(f)
			spec := f.soloSpec(10, 0)
			spec.Agents[0].Capabilities.Tools = append(spec.Agents[0].Capabilities.Tools, "run")
			f.confine = func(ctx context.Context, _ sandbox.Policy, _, _ string) (*exec.Cmd, error) {
				return exec.CommandContext(ctx, "true"), nil
			}
			f.startAndDie(t, spec)
			f.reap(t)
			// The host the run is recovered on cannot confine run.
			f.confine = func(context.Context, sandbox.Policy, string, string) (*exec.Cmd, error) {
				return nil, fmt.Errorf("%w: no sandbox here", sandbox.ErrUnavailable)
			}
			return spec, f.engine(t)
		}, agentflow.ErrNoConfinableRun, "solo:"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			f := newRecoverFixture(t)
			spec, e := c.setup(t, f)
			before := f.snapshot(t)
			_, err := f.recover(t, e, spec)
			if !errors.Is(err, c.want) || !strings.Contains(err.Error(), c.says) {
				t.Fatalf("err = %v, want %v saying %q", err, c.want, c.says)
			}
			if f.snapshot(t) != before {
				t.Fatal("a refusal changed the state directory")
			}
		})
	}
}
