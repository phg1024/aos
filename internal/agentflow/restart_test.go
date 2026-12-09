package agentflow_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/lease"
	"aos/internal/runtime"
	"aos/internal/supervisor"
	"aos/internal/tools"
)

// script is one agent's scripted backend: replies in order, each built
// from the request, so a step can see the process and its history. It
// keeps every request's history. The same script answers the agent's
// successors, continuing where it was.
type script struct {
	mu      sync.Mutex
	replies []func(runtime.GenerateRequest) runtime.GenerateResult
	seen    []runtime.GenerateRequest
}

func (s *script) Generate(_ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := len(s.seen)
	s.seen = append(s.seen, request)
	if n >= len(s.replies) {
		return runtime.GenerateResult{}, errors.New("script exhausted")
	}
	return s.replies[n](request), nil
}

func (s *script) requests() []runtime.GenerateRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]runtime.GenerateRequest(nil), s.seen...)
}

func reply(result runtime.GenerateResult) func(runtime.GenerateRequest) runtime.GenerateResult {
	return func(runtime.GenerateRequest) runtime.GenerateResult { return result }
}

func toolStep(name string, args map[string]string) func(runtime.GenerateRequest) runtime.GenerateResult {
	return reply(runtime.GenerateResult{Action: runtime.GenerateAction{Type: "tool", ToolCall: &runtime.ToolCall{Name: name, Args: args}}})
}

func exitStep(code int, retryable bool, reason string) func(runtime.GenerateRequest) runtime.GenerateResult {
	return reply(runtime.GenerateResult{Action: runtime.GenerateAction{Type: "exit", ExitStatus: &kernel.ExitStatus{Code: code, Reason: reason, Retryable: retryable}}})
}

func delegateStep(agentID string) func(runtime.GenerateRequest) runtime.GenerateResult {
	return reply(runtime.GenerateResult{Action: runtime.GenerateAction{Type: "delegate", Delegate: &runtime.DelegateCall{AgentID: agentID, Goal: "do the work"}}})
}

type scripts map[string]*script

func (s scripts) BackendFor(agent agentflow.AgentSpec, _ agentflow.WorkflowSpec) (runtime.Backend, error) {
	if backend, ok := s[agent.ID]; ok {
		return backend, nil
	}
	return nil, errors.New("no script for " + agent.ID)
}

type restartFixture struct {
	kernel    *kernel.Kernel
	store     *artifact.Store
	leases    *lease.Manager
	workspace string
}

func newRestartFixture(t *testing.T) restartFixture {
	t.Helper()
	root := t.TempDir()
	k, err := kernel.New(filepath.Join(root, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := artifact.New(filepath.Join(root, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	leases, err := lease.New(filepath.Join(root, "leases"), k)
	if err != nil {
		t.Fatal(err)
	}
	workspace, _ := filepath.EvalSymlinks(t.TempDir())
	return restartFixture{kernel: k, store: store, leases: leases, workspace: workspace}
}

// spec is a coordinator that delegates to worker, which has policy.
func (f restartFixture) spec(policy *supervisor.RestartPolicy, maxSteps int) agentflow.WorkflowSpec {
	worker := capability.Set{Tools: []string{"write_file", "read_file", "acquire_lease"}, ReadPaths: []string{f.workspace}, WritePaths: []string{f.workspace}}
	return agentflow.WorkflowSpec{
		Name:       "restarts",
		EntryAgent: "coordinator",
		Agents: []agentflow.AgentSpec{
			{ID: "coordinator", SystemPrompt: "Delegate.", AllowedAgents: []string{"worker"}, Capabilities: capability.Union(capability.Set{Tools: []string{"spawn_agent"}}, worker),
				Mounts: []capability.Mount{{Name: tools.WorkspaceMount, HostPath: f.workspace}}},
			{ID: "worker", SystemPrompt: "Work.", MaxSteps: maxSteps, Capabilities: worker, Restart: policy,
				Mounts: []capability.Mount{{Name: tools.WorkspaceMount, HostPath: f.workspace}}},
		},
	}
}

func (f restartFixture) run(t *testing.T, ctx context.Context, spec agentflow.WorkflowSpec, backends scripts) (agentflow.RunSummary, []agentflow.TraceEvent) {
	t.Helper()
	var mu sync.Mutex
	var trace []agentflow.TraceEvent
	engine := agentflow.Engine{Kernel: f.kernel, Artifacts: f.store, Leases: f.leases, Tools: tools.NewRuntime(), Factory: backends,
		Trace: func(event agentflow.TraceEvent) {
			mu.Lock()
			trace = append(trace, event)
			mu.Unlock()
		}}
	summary, err := engine.Run(ctx, spec, agentflow.RunRequest{Goal: "go"})
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	return summary, trace
}

func (f restartFixture) events(t *testing.T, eventType string) []kernel.Event {
	t.Helper()
	events, err := f.kernel.Events()
	if err != nil {
		t.Fatal(err)
	}
	var out []kernel.Event
	for _, event := range events {
		if event.Type == eventType {
			out = append(out, event)
		}
	}
	return out
}

func (f restartFixture) workers(t *testing.T) []kernel.Process {
	t.Helper()
	processes, _ := f.kernel.Processes()
	var out []kernel.Process
	for _, process := range processes {
		if process.Role == "agent:worker" {
			out = append(out, process)
		}
	}
	return out
}

func historyText(request runtime.GenerateRequest) string {
	var b strings.Builder
	for _, message := range request.History {
		b.WriteString(message.Content)
		b.WriteString("\n")
	}
	return b.String()
}

// The coordinator's delegate result, as its next request shows it.
func delegateNote(t *testing.T, coordinator *script) string {
	t.Helper()
	requests := coordinator.requests()
	if len(requests) < 2 {
		t.Fatalf("the coordinator made %d calls", len(requests))
	}
	return historyText(requests[1])
}

// A worker that exits retryably once is recovered from the checkpoint its
// exit names, through the exclusive Recover, and the coordinator sees one
// success. supervisor.restart names the predecessor, the attempt, the
// checkpoint and the backoff.
func TestTransientChildRestartsFromCheckpoint(t *testing.T) {
	f := newRestartFixture(t)
	target := filepath.Join(f.workspace, "notes.txt")
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		toolStep("write_file", map[string]string{"path": target, "content": "step one"}),
		exitStep(1, true, "flaky dependency"),
		exitStep(0, false, "done after restart"),
	}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "coordinated")}}
	summary, trace := f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 2, Within: "1m", Backoff: "0s"}, 8), scripts{"worker": worker, "coordinator": coordinator})
	if summary.ExitStatus.Code != 0 {
		t.Fatalf("summary = %+v", summary.ExitStatus)
	}
	workers := f.workers(t)
	if len(workers) != 2 {
		t.Fatalf("%d worker processes", len(workers))
	}
	first, second := workers[0], workers[1]
	if first.PID > second.PID {
		first, second = second, first
	}
	restarts := f.events(t, agentflow.RestartEvent)
	if len(restarts) != 1 || restarts[0].ProcessID != second.PID || restarts[0].Data["predecessor"] != first.PID || restarts[0].Data["attempt"] != "1" ||
		restarts[0].Data["checkpoint"] != first.ExitStatus.Checkpoint || restarts[0].Data["backoff"] != "0s" || restarts[0].Data["reason"] != "flaky dependency" {
		t.Fatalf("supervisor.restart = %+v (first %+v)", restarts, first.ExitStatus)
	}
	if first.SupersededBy != second.PID || second.Metadata["resumed_from"] != first.PID {
		t.Fatalf("superseded_by %q, resumed_from %q", first.SupersededBy, second.Metadata["resumed_from"])
	}
	// The successor continued from the checkpoint: its first request has
	// the write it did before.
	if requests := worker.requests(); len(requests) != 3 || !strings.Contains(historyText(requests[2]), "\"content\":\"step one\"") || requests[2].Process.PID != second.PID {
		t.Fatalf("the restarted request did not continue the checkpoint: %q", historyText(worker.requests()[2]))
	}
	if note := delegateNote(t, coordinator); !strings.Contains(note, "done after restart") || strings.Contains(note, "flaky") {
		t.Fatalf("the coordinator saw: %s", note)
	}
	kinds := ""
	for _, event := range trace {
		if event.AgentID == "worker" {
			kinds += event.Kind + ","
		}
	}
	if !strings.Contains(kinds, "exit,restart,") {
		t.Fatalf("trace: %s", kinds)
	}
}

// A worker that always fails retryably is restarted max times within the
// window, then ends with a final exit naming the intensity, which the
// coordinator sees; the engine does not restart the coordinator.
func TestRestartIntensityEscalates(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{}
	for i := 0; i < 10; i++ {
		worker.replies = append(worker.replies, exitStep(1, true, "always fails"))
	}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "handled the failure")}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 2, Within: "1m", Backoff: "0s"}, 8), scripts{"worker": worker, "coordinator": coordinator})
	if n := len(f.workers(t)); n != 3 {
		t.Fatalf("%d worker processes, want 3 (2 restarts)", n)
	}
	if n := len(f.events(t, agentflow.RestartEvent)); n != 2 {
		t.Fatalf("%d restarts", n)
	}
	escalated := f.events(t, agentflow.EscalatedEvent)
	if len(escalated) != 1 || escalated[0].Data["restarts"] != "2" || escalated[0].Data["max"] != "2" {
		t.Fatalf("supervisor.escalated = %+v", escalated)
	}
	note := delegateNote(t, coordinator)
	if !strings.Contains(note, agentflow.RestartIntensityReason) || !strings.Contains(note, "exit_retryable=false") {
		t.Fatalf("the coordinator saw: %s", note)
	}
	coordinators := 0
	processes, _ := f.kernel.Processes()
	for _, process := range processes {
		if process.Role == "agent:coordinator" {
			coordinators++
		}
	}
	if coordinators != 1 {
		t.Fatalf("%d coordinator processes", coordinators)
	}
}

// An empty policy still bounds restarts: the defaults allow 3.
func TestDefaultPolicyIsBounded(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{}
	for i := 0; i < 10; i++ {
		worker.replies = append(worker.replies, exitStep(1, true, "always fails"))
	}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	engine := agentflow.Engine{Kernel: f.kernel, Artifacts: f.store, Leases: f.leases, Tools: tools.NewRuntime(), Factory: scripts{"worker": worker, "coordinator": coordinator},
		Sleep: func(context.Context, time.Duration) {}}
	if _, err := engine.Run(context.Background(), f.spec(&supervisor.RestartPolicy{}, 8), agentflow.RunRequest{Goal: "go"}); err != nil {
		t.Fatal(err)
	}
	if n := len(f.workers(t)); n != supervisor.DefaultMax+1 {
		t.Fatalf("%d worker processes, want %d", n, supervisor.DefaultMax+1)
	}
}

// Restarts continue the predecessor's usage: the step count goes on from
// the checkpoint, so a worker that used its steps is not restarted, and
// the coordinator sees its exit unchanged.
func TestRestartsChargeTheSameAccount(t *testing.T) {
	f := newRestartFixture(t)
	target := filepath.Join(f.workspace, "a.txt")
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		toolStep("write_file", map[string]string{"path": target, "content": "1"}),
		exitStep(1, true, "first failure"),
		exitStep(1, true, "second failure"),
		exitStep(0, false, "never reached"),
	}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 5, Backoff: "0s"}, 3), scripts{"worker": worker, "coordinator": coordinator})
	if n := len(worker.requests()); n != 3 {
		t.Fatalf("the worker made %d calls, want 3: steps continue across the restart", n)
	}
	workers := f.workers(t)
	if len(workers) != 2 {
		t.Fatalf("%d worker processes, want 2", len(workers))
	}
	skipped := f.events(t, agentflow.NotRestartedEvent)
	if len(skipped) != 1 || skipped[0].Data["cause"] != "budget_spent" || !strings.Contains(skipped[0].Data["detail"], "3 of 3 steps") {
		t.Fatalf("supervisor.not_restarted = %+v", skipped)
	}
	if note := delegateNote(t, coordinator); !strings.Contains(note, "second failure") || !strings.Contains(note, "exit_retryable=true") {
		t.Fatalf("the coordinator saw: %s", note)
	}
}

// A non-retryable exit is final: no restart, no restart events.
func TestNonRetryableExitIsFinal(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{exitStep(2, false, "bad input"), exitStep(0, false, "never")}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 3, Backoff: "0s"}, 8), scripts{"worker": worker, "coordinator": coordinator})
	if len(f.workers(t)) != 1 || len(f.events(t, agentflow.RestartEvent))+len(f.events(t, agentflow.NotRestartedEvent))+len(f.events(t, agentflow.EscalatedEvent)) != 0 {
		t.Fatal("a final exit was supervised")
	}
	if note := delegateNote(t, coordinator); !strings.Contains(note, "bad input") {
		t.Fatalf("the coordinator saw: %s", note)
	}
}

// Without a policy nothing changes: the retryable exit goes to the
// coordinator as it is.
func TestNoPolicyNoRestart(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{exitStep(1, true, "flaky"), exitStep(0, false, "never")}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	f.run(t, context.Background(), f.spec(nil, 8), scripts{"worker": worker, "coordinator": coordinator})
	if len(f.workers(t)) != 1 || len(f.events(t, agentflow.RestartEvent)) != 0 {
		t.Fatal("restarted without a policy")
	}
	if note := delegateNote(t, coordinator); !strings.Contains(note, "flaky") || !strings.Contains(note, "exit_retryable=true") {
		t.Fatalf("the coordinator saw: %s", note)
	}
}

// Steps 2 and 4: a call the failed attempt started and never finished
// reaches the restarted worker before its first step.
func TestOpenIntentReachesRestartedChild(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		func(request runtime.GenerateRequest) runtime.GenerateResult {
			// As if the process recorded an intent and died in the command.
			if _, err := f.kernel.RecordEvent(request.Process.PID, runtime.ToolStartedEvent, map[string]string{"tool": "run", "target": "make deploy"}); err != nil {
				t.Error(err)
			}
			return runtime.GenerateResult{Action: runtime.GenerateAction{Type: "exit", ExitStatus: &kernel.ExitStatus{Code: 1, Reason: "lost the command", Retryable: true}}}
		},
		exitStep(0, false, "checked"),
	}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Backoff: "0s"}, 8), scripts{"worker": worker, "coordinator": coordinator})
	requests := worker.requests()
	if len(requests) != 2 || !strings.Contains(historyText(requests[1]), `tool_interrupted name=run target="make deploy"`) {
		t.Fatalf("the restarted worker's first request: %s", historyText(requests[len(requests)-1]))
	}
}

// Steps 3 and 4: the lease the failed attempt held moves to the restarted
// worker, whose write under it is not fenced.
func TestLeasesTransferOnRestart(t *testing.T) {
	f := newRestartFixture(t)
	target := filepath.Join(f.workspace, "a.txt")
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		toolStep("acquire_lease", map[string]string{"resource": "a.txt", "ttl": "1h"}),
		exitStep(1, true, "flaky"),
		toolStep("write_file", map[string]string{"path": target, "content": "after restart"}),
		exitStep(0, false, "done"),
	}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Backoff: "0s"}, 8), scripts{"worker": worker, "coordinator": coordinator})
	if data, _ := os.ReadFile(target); string(data) != "after restart" {
		t.Fatalf("file = %q", data)
	}
	if fenced := f.events(t, "lease.fenced"); len(fenced) != 0 {
		t.Fatalf("the successor's write was fenced: %+v", fenced)
	}
	if transferred := f.events(t, "lease.transferred"); len(transferred) != 1 || transferred[0].Data["token"] != "2" {
		t.Fatalf("lease.transferred = %+v", transferred)
	}
}

// The backoff is waited before the restart, on the delegating agent's
// time (children run one at a time, inside the delegate call); a run
// stopped during the backoff is not restarted, and its exit stands.
func TestBackoffWaitsAndStopsWithTheRun(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{exitStep(1, true, "flaky"), exitStep(0, false, "done")}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	start := time.Now()
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Backoff: "300ms"}, 8), scripts{"worker": worker, "coordinator": coordinator})
	if elapsed := time.Since(start); elapsed < 300*time.Millisecond {
		t.Fatalf("the run took %s; the backoff was not waited", elapsed)
	}
	if restarts := f.events(t, agentflow.RestartEvent); len(restarts) != 1 || restarts[0].Data["backoff"] != "300ms" {
		t.Fatalf("supervisor.restart = %+v", restarts)
	}

	g := newRestartFixture(t)
	worker = &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{exitStep(1, true, "flaky"), exitStep(0, false, "done")}}
	coordinator = &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "done")}}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	// Stop once the worker has exited, which puts the run in its backoff. A
	// fixed delay could stop it before a loaded machine had started the worker.
	go func() {
		for ctx.Err() == nil {
			if workers := g.workers(t); len(workers) == 1 && workers[0].State == kernel.StateExited {
				cancel()
				return
			}
			time.Sleep(10 * time.Millisecond)
		}
	}()
	engine := agentflow.Engine{Kernel: g.kernel, Artifacts: g.store, Leases: g.leases, Tools: tools.NewRuntime(), Factory: scripts{"worker": worker, "coordinator": coordinator}}
	start = time.Now()
	engine.Run(ctx, g.spec(&supervisor.RestartPolicy{Backoff: "30s"}, 8), agentflow.RunRequest{Goal: "go"})
	if elapsed := time.Since(start); elapsed > 5*time.Second {
		t.Fatalf("a cancelled run waited out its backoff: %s", elapsed)
	}
	if len(g.workers(t)) != 1 || len(g.events(t, agentflow.RestartEvent)) != 0 {
		t.Fatal("restarted after the run was stopped")
	}
}

// An invalid restart policy is refused with the spec.
func TestInvalidRestartPolicyIsRefused(t *testing.T) {
	f := newRestartFixture(t)
	spec := f.spec(&supervisor.RestartPolicy{Within: "soon"}, 8)
	if err := spec.Validate(); !errors.Is(err, agentflow.ErrWorkflowSpecInvalid) || !strings.Contains(err.Error(), "worker") {
		t.Fatalf("validate: %v", err)
	}
}

func waitStep(question string) func(runtime.GenerateRequest) runtime.GenerateResult {
	return reply(runtime.GenerateResult{Action: runtime.GenerateAction{Type: "wait", Message: question}})
}

// The intensity counts restarts across waits: a worker that fails, is
// restarted, waits for its coordinator, is resumed and fails again, is
// restarted max times within the window in all, not max times per
// resume, then escalates, and the coordinator is told. (A fresh delegation
// after that starts a new process chain: the coordinator's choice.)
func TestRestartIntensityHoldsAcrossResumes(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		exitStep(1, true, "fails after each answer"), waitStep("which way?"),
		exitStep(1, true, "fails after each answer"), waitStep("which way?"),
		exitStep(1, true, "fails after each answer"), waitStep("which way?"),
		exitStep(0, false, "never"),
	}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		delegateStep("worker"), delegateStep("worker"), delegateStep("worker"), exitStep(0, false, "done"),
	}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 2, Within: "1m", Backoff: "0s"}, 30), scripts{"worker": worker, "coordinator": coordinator})
	restarts := f.events(t, agentflow.RestartEvent)
	if len(restarts) != 2 || restarts[0].Data["attempt"] != "1" || restarts[1].Data["attempt"] != "2" {
		t.Fatalf("restarts across resumes = %+v, want attempts 1 and 2", restarts)
	}
	if escalated := f.events(t, agentflow.EscalatedEvent); len(escalated) != 1 || escalated[0].Data["restarts"] != "2" || escalated[0].ProcessID != restarts[1].ProcessID {
		t.Fatalf("supervisor.escalated = %+v", escalated)
	}
	requests := coordinator.requests()
	if len(requests) != 4 || !strings.Contains(historyText(requests[3]), agentflow.RestartIntensityReason) {
		t.Fatalf("the coordinator's last request: %s", historyText(requests[len(requests)-1]))
	}
	if n := len(f.workers(t)); n != 3 {
		t.Fatalf("%d worker processes, want 3", n)
	}
}

// The reviewer's probe: a window shorter than a restart cycle never fills,
// so on v0.1.3 {max 2, within 1ns} restarted until the step limit (20
// workers, 19 restarts, no escalation). Such a window is now refused with
// the spec, naming the agent, and nothing runs.
func TestWindowTooShortToFillIsRefused(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{}
	for i := 0; i < 30; i++ {
		worker.replies = append(worker.replies, exitStep(1, true, "always fails"))
	}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "handled")}}
	engine := agentflow.Engine{Kernel: f.kernel, Artifacts: f.store, Leases: f.leases, Tools: tools.NewRuntime(), Factory: scripts{"worker": worker, "coordinator": coordinator}}
	for _, policy := range []supervisor.RestartPolicy{
		{Max: 2, Within: "1ns", Backoff: "0s"},
		// The backoffs of 3 restarts (1s, 2s, 4s) outlast the window.
		{Within: "5s"},
	} {
		_, err := engine.Run(context.Background(), f.spec(&policy, 20), agentflow.RunRequest{Goal: "go"})
		if !errors.Is(err, agentflow.ErrWorkflowSpecInvalid) || !strings.Contains(err.Error(), "agent worker") || !strings.Contains(err.Error(), "within") {
			t.Fatalf("%+v: run: %v", policy, err)
		}
	}
	if processes, _ := f.kernel.Processes(); len(processes) != 0 {
		t.Fatalf("%d processes ran", len(processes))
	}
}

// The total bounds a chain whose restarts come too slowly to fill any
// window: here the kernel clock moves 2 minutes per reading, so no two
// restarts fall within the 1 minute window. The default total, 10, stops
// it, and the coordinator is told which bound was reached.
func TestTotalBoundsRestartsTheWindowMisses(t *testing.T) {
	f := newRestartFixture(t)
	var mu sync.Mutex
	at := time.Date(2026, 11, 2, 12, 0, 0, 0, time.UTC)
	f.kernel.SetClocks(func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		at = at.Add(2 * time.Minute)
		return at
	}, func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return at.Add(2 * time.Minute)
	})
	worker := &script{}
	for i := 0; i < 30; i++ {
		worker.replies = append(worker.replies, exitStep(1, true, "always fails"))
	}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "handled")}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 2, Within: "1m", Backoff: "0s"}, 30), scripts{"worker": worker, "coordinator": coordinator})
	if n := len(f.workers(t)); n != supervisor.DefaultTotal+1 {
		t.Fatalf("%d worker processes, want %d", n, supervisor.DefaultTotal+1)
	}
	if n := len(f.events(t, agentflow.RestartEvent)); n != supervisor.DefaultTotal {
		t.Fatalf("%d restarts", n)
	}
	escalated := f.events(t, agentflow.EscalatedEvent)
	if len(escalated) != 1 || escalated[0].Data["in_all"] != "10" || escalated[0].Data["total"] != "10" || escalated[0].Data["restarts"] != "0" {
		t.Fatalf("supervisor.escalated = %+v", escalated)
	}
	if note := delegateNote(t, coordinator); !strings.Contains(note, "10 restarts in all (total 10)") || !strings.Contains(note, "exit_retryable=false") {
		t.Fatalf("the coordinator saw: %s", note)
	}
}

// refusal is a driver error that says the same request fails the same way.
type refusal struct{}

func (refusal) Error() string   { return "404 model not found" }
func (refusal) Temporary() bool { return false }

// refusing refuses every call while refuse is set, then answers from script.
type refusing struct {
	mu     sync.Mutex
	refuse bool
	calls  int
	script *script
}

func (r *refusing) Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	r.mu.Lock()
	r.calls++
	refuse := r.refuse
	r.mu.Unlock()
	if refuse {
		return runtime.GenerateResult{}, refusal{}
	}
	return r.script.Generate(ctx, request)
}

// A call the driver refuses for good is not resent by a restart policy: the
// worker exits once, classed refused, its failure reaches the coordinator
// once, and supervisor.not_restarted says why. The chain stays open, so an
// operator who fixed the cause recovers it.
func TestARefusedCallIsNotRestarted(t *testing.T) {
	f := newRestartFixture(t)
	worker := &refusing{refuse: true, script: &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{exitStep(0, false, "done after the operator's fix")}}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "handled the failure")}}
	backends := map[string]runtime.Backend{"worker": worker, "coordinator": coordinator}
	engine := agentflow.Engine{Kernel: f.kernel, Artifacts: f.store, Leases: f.leases, Tools: tools.NewRuntime(), Factory: backendMap(backends)}
	if _, err := engine.Run(context.Background(), f.spec(&supervisor.RestartPolicy{Max: 3, Within: "10m", Backoff: "0s"}, 8), agentflow.RunRequest{Goal: "go"}); err != nil {
		t.Fatal(err)
	}
	if worker.calls != 1 {
		t.Fatalf("the refused call went out %d times", worker.calls)
	}
	workers := f.workers(t)
	if len(workers) != 1 {
		t.Fatalf("%d worker processes", len(workers))
	}
	first := workers[0]
	if status := first.ExitStatus; status == nil || status.Code != 1 || !status.Retryable || status.Class != kernel.ExitClassRefused || status.Checkpoint == "" || first.Closed {
		t.Fatalf("the worker = %+v (closed %t)", first.ExitStatus, first.Closed)
	}
	if n := len(f.events(t, agentflow.RestartEvent)) + len(f.events(t, agentflow.EscalatedEvent)); n != 0 {
		t.Fatalf("%d restart or escalation events", n)
	}
	declined := f.events(t, agentflow.NotRestartedEvent)
	if len(declined) != 1 || declined[0].ProcessID != first.PID || declined[0].Data["cause"] != "refused" || !strings.Contains(declined[0].Data["detail"], "404 model not found") {
		t.Fatalf("supervisor.not_restarted = %+v", declined)
	}
	exited := 0
	for _, event := range f.events(t, "process.exited") {
		if event.ProcessID == first.PID {
			exited++
			if event.Data["class"] != kernel.ExitClassRefused {
				t.Fatalf("process.exited = %+v", event.Data)
			}
		}
	}
	if exited != 1 {
		t.Fatalf("the worker exited %d times", exited)
	}
	if note := delegateNote(t, coordinator); strings.Count(note, "404 model not found") != 1 || !strings.Contains(note, "exit_retryable=true") {
		t.Fatalf("the coordinator saw: %s", note)
	}
	// The operator fixes the endpoint and recovers the worker.
	worker.mu.Lock()
	worker.refuse = false
	worker.mu.Unlock()
	operator := &runtime.AgentRuntime{Kernel: f.kernel, Artifacts: f.store, Leases: f.leases, Tools: tools.NewRuntime(), Backend: worker}
	recovered, err := operator.Recover(context.Background(), first.PID, "", nil, runtime.RunOptions{})
	if err != nil || recovered.ExitStatus.Code != 0 {
		t.Fatalf("the operator's Recover = %+v, %v", recovered.ExitStatus, err)
	}
}

// An agent cannot class its own exit: the runtime clears Class, so a model
// cannot exempt a failure from its restart policy.
func TestAnAgentCannotClassItsExit(t *testing.T) {
	f := newRestartFixture(t)
	worker := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{
		reply(runtime.GenerateResult{Action: runtime.GenerateAction{Type: "exit", ExitStatus: &kernel.ExitStatus{Code: 1, Reason: "flaky", Retryable: true, Class: kernel.ExitClassRefused}}}),
		exitStep(0, false, "done after restart"),
	}}
	coordinator := &script{replies: []func(runtime.GenerateRequest) runtime.GenerateResult{delegateStep("worker"), exitStep(0, false, "coordinated")}}
	f.run(t, context.Background(), f.spec(&supervisor.RestartPolicy{Max: 2, Within: "1m", Backoff: "0s"}, 8), scripts{"worker": worker, "coordinator": coordinator})
	if n := len(f.events(t, agentflow.RestartEvent)); n != 1 {
		t.Fatalf("%d restarts", n)
	}
	for _, process := range f.workers(t) {
		if process.ExitStatus != nil && process.ExitStatus.Class != "" {
			t.Fatalf("an agent's exit kept class %q", process.ExitStatus.Class)
		}
	}
}

type backendMap map[string]runtime.Backend

func (m backendMap) BackendFor(agent agentflow.AgentSpec, _ agentflow.WorkflowSpec) (runtime.Backend, error) {
	if backend, ok := m[agent.ID]; ok {
		return backend, nil
	}
	return nil, errors.New("no backend for " + agent.ID)
}
