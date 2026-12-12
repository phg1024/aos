package agentflow_test

import (
	"context"
	"errors"
	"fmt"
	"os/exec"
	"slices"
	"strings"
	"sync"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/capability"
	"aos/internal/sandbox"
	"aos/internal/tools"
)

// confineRefusing is a sandbox that refuses any policy with a read-only root
// under refuse, naming it, and builds a harmless command otherwise.
func confineRefusing(refuse string, checked *[]string, mu *sync.Mutex) func(context.Context, sandbox.Policy, string, string) (*exec.Cmd, error) {
	return func(ctx context.Context, p sandbox.Policy, dir, command string) (*exec.Cmd, error) {
		mu.Lock()
		*checked = append(*checked, strings.Join(p.ReadOnly, ","))
		mu.Unlock()
		for _, path := range p.ReadOnly {
			if strings.HasPrefix(path, refuse) {
				return nil, fmt.Errorf("%w: %s cannot be kept read-only here", sandbox.ErrUnavailable, path)
			}
		}
		return exec.CommandContext(ctx, "true"), nil
	}
}

func runRole(id, mount string) agentflow.AgentSpec {
	return agentflow.AgentSpec{ID: id, SystemPrompt: "Work.", MaxSteps: 3,
		Mounts:       []capability.Mount{{Name: "tools", HostPath: mount, ReadOnly: true}, {Name: "w", HostPath: "/w"}},
		Capabilities: capability.Set{Tools: []string{"run"}, ReadPaths: []string{mount}, WritePaths: []string{"/w"}}}
}

func confineFixture(t *testing.T, refuse string, completer *sequenceCompleter) (exitFixture, *[]agentflow.TraceEvent, *[]string) {
	f := newExitFixture(t, completer)
	var mu sync.Mutex
	var checked []string
	var trace []agentflow.TraceEvent
	rt := tools.NewRuntime()
	rt.Confine = confineRefusing(refuse, &checked, &mu)
	f.engine.Tools = rt
	f.engine.Trace = func(ev agentflow.TraceEvent) { trace = append(trace, ev) }
	return f, &trace, &checked
}

// eval5 S5: every role that held run had the review tools mounted where its
// run could not be confined, and each run was refused one by one, for hours.
// Now the workflow is refused before any model call, naming each role and the path.
func TestAWorkflowWithNoConfinableRunIsRefusedAtStart(t *testing.T) {
	completer := &sequenceCompleter{actions: []map[string]any{exitWith(0, "done", false)}}
	f, trace, _ := confineFixture(t, "/opt/review", completer)
	spec := agentflow.WorkflowSpec{Name: "team", EntryAgent: "lead", Agents: []agentflow.AgentSpec{
		{ID: "lead", SystemPrompt: "Lead.", AllowedAgents: []string{"finder", "verifier"},
			Mounts:       []capability.Mount{{Name: "tools", HostPath: "/opt/review", ReadOnly: true}, {Name: "w", HostPath: "/w"}},
			Capabilities: capability.Set{Tools: []string{"spawn_agent"}},
			Delegable:    capability.Set{Tools: []string{"run"}, ReadPaths: []string{"/opt/review"}, WritePaths: []string{"/w"}}},
		runRole("finder", "/opt/review"), runRole("verifier", "/opt/review/bin"),
	}}
	_, err := f.engine.Run(context.Background(), spec, agentflow.RunRequest{Goal: "review"})
	if !errors.Is(err, agentflow.ErrNoConfinableRun) {
		t.Fatalf("got %v, want ErrNoConfinableRun", err)
	}
	for _, want := range []string{"finder:", "verifier:", "/opt/review cannot be kept read-only", "/opt/review/bin", tools.ErrRunUnconfined.Error()} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("the refusal does not name %q:\n%v", want, err)
		}
	}
	if completer.calls != 0 {
		t.Errorf("the model was called %d times", completer.calls)
	}
	if processes, _ := f.kernel.Processes(); len(processes) != 0 {
		t.Errorf("processes were spawned: %v", processes)
	}
	if len(*trace) != 0 {
		t.Errorf("trace: %+v", *trace)
	}
}

// One role that cannot run among others that can: the workflow starts, and
// the trace names the role at the start and again when it is spawned.
func TestARoleThatCannotRunIsTracedAtStartAndAtSpawn(t *testing.T) {
	completer := &sequenceCompleter{actions: []map[string]any{delegateAction("finder"), exitAction("found"), exitAction("done")}}
	f, trace, _ := confineFixture(t, "/opt/review", completer)
	spec := agentflow.WorkflowSpec{Name: "pair", EntryAgent: "lead", Agents: []agentflow.AgentSpec{
		{ID: "lead", SystemPrompt: "Lead.", AllowedAgents: []string{"finder", "verifier"},
			Mounts: []capability.Mount{{Name: "tools", HostPath: "/opt/review", ReadOnly: true},
				{Name: "srv", HostPath: "/srv/review-tools", ReadOnly: true}, {Name: "w", HostPath: "/w"}},
			Capabilities: capability.Set{Tools: []string{"spawn_agent"}},
			Delegable:    capability.Set{Tools: []string{"run"}, ReadPaths: []string{"/opt/review", "/srv/review-tools"}, WritePaths: []string{"/w"}}},
		runRole("finder", "/opt/review"), runRole("verifier", "/srv/review-tools"),
	}}
	if _, err := f.engine.Run(context.Background(), spec, agentflow.RunRequest{Goal: "review"}); err != nil {
		t.Fatalf("run: %v", err)
	}
	var lines []agentflow.TraceEvent
	for _, ev := range *trace {
		if ev.Kind == agentflow.RunUnconfinableTrace {
			lines = append(lines, ev)
		}
	}
	if len(lines) != 2 {
		t.Fatalf("run_unconfinable lines: %+v", lines)
	}
	if !strings.HasPrefix(lines[0].Detail, "finder: ") || lines[0].AgentID != "" {
		t.Errorf("at the start: %+v", lines[0])
	}
	if lines[1].AgentID != "finder" || lines[1].PID == "" || !strings.Contains(lines[1].Detail, "/opt/review") {
		t.Errorf("at the spawn: %+v", lines[1])
	}
	for _, ev := range lines {
		if strings.Contains(ev.Detail, "verifier") {
			t.Errorf("the verifier can run: %+v", ev)
		}
	}
}

// No role holds run, or the one that does has unconfined_run: nothing is checked.
func TestNoRunNoConfinementCheck(t *testing.T) {
	for name, spec := range map[string]agentflow.WorkflowSpec{
		"no run": soloSpec(3),
		"unconfined": {Name: "u", EntryAgent: "solver", Agents: []agentflow.AgentSpec{func() agentflow.AgentSpec {
			a := runRole("solver", "/opt/review")
			a.Capabilities.UnconfinedRun = true
			return a
		}()}},
	} {
		t.Run(name, func(t *testing.T) {
			f, trace, checked := confineFixture(t, "/opt/review", &sequenceCompleter{actions: []map[string]any{exitWith(0, "done", false)}})
			if _, err := f.engine.Run(context.Background(), spec, agentflow.RunRequest{Goal: "go"}); err != nil {
				t.Fatalf("run: %v", err)
			}
			if len(*checked) != 0 || slices.ContainsFunc(*trace, func(ev agentflow.TraceEvent) bool { return ev.Kind == agentflow.RunUnconfinableTrace }) {
				t.Errorf("checked %v; trace %+v", *checked, *trace)
			}
		})
	}
}
