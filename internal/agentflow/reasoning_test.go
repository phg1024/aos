package agentflow_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/capability"
	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// infoRecorder notes each call's info, then answers as next does.
type infoRecorder struct {
	mu    sync.Mutex
	infos []runtime.CallInfo
	next  agentflow.JSONCompleter
}

func (r *infoRecorder) CompleteJSON(ctx context.Context, systemPrompt, userPrompt string, target any) error {
	info, _ := runtime.CallInfoFrom(ctx)
	r.mu.Lock()
	r.infos = append(r.infos, info)
	r.mu.Unlock()
	return r.next.CompleteJSON(ctx, systemPrompt, userPrompt, target)
}

func reasoningSpec(coordinator, writer *agentflow.ReasoningSpec) agentflow.WorkflowSpec {
	return agentflow.WorkflowSpec{
		Name:       "reasoning-mix",
		EntryAgent: "coordinator",
		Agents: []agentflow.AgentSpec{
			{ID: "coordinator", SystemPrompt: "Delegate, then finish.", AllowedAgents: []string{"writer"}, Reasoning: coordinator,
				Capabilities: capability.Set{Tools: []string{"spawn_agent"}}, Delegable: capability.Set{Tools: []string{"write_file"}}},
			{ID: "writer", SystemPrompt: "Write the file, then exit.", Reasoning: writer, Capabilities: capability.Set{Tools: []string{"write_file"}}},
		},
	}
}

// runReasoningMix runs a coordinator that delegates to a writer and
// returns each call's info and the run.started data.
func runReasoningMix(t *testing.T, coordinator, writer *agentflow.ReasoningSpec) ([]runtime.CallInfo, map[string]string) {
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
	outputPath := filepath.Join(root, "workspace", "combined.txt")
	recorder := &infoRecorder{next: completerWithOutput{base: &scriptedCompleter{}, outputPath: outputPath}}
	engine := agentflow.Engine{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Factory: agentflow.StaticBackendFactory{Completer: recorder}}
	if _, err := engine.Run(context.Background(), reasoningSpec(coordinator, writer), agentflow.RunRequest{Goal: "Write the output file", OutputPath: outputPath}); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(outputPath); err != nil || string(got) != "writer artifact" {
		t.Fatalf("output %q, %v", got, err)
	}
	events, err := k.Events()
	if err != nil {
		t.Fatal(err)
	}
	for _, event := range events {
		if event.Type == "run.started" {
			return recorder.infos, event.Data
		}
	}
	t.Fatal("no run.started")
	return nil, nil
}

// Reasoning is per agent: each agent's calls carry its own setting, and
// run.started says a setting is in use. Without one, no call carries it
// and run.started has no reasoning field.
func TestReasoningIsPerAgent(t *testing.T) {
	for _, writer := range []*agentflow.ReasoningSpec{nil, {Mode: "budget", BudgetTokens: 512}} {
		infos, started := runReasoningMix(t, &agentflow.ReasoningSpec{Mode: "off"}, writer)
		if started[agentflow.ReasoningField] != agentflow.ReasoningV1 {
			t.Fatalf("run.started = %+v", started)
		}
		seen := map[string]int{}
		for _, info := range infos {
			seen[info.AgentID]++
			want := ""
			switch {
			case info.AgentID == "coordinator":
				want = "off"
			case writer != nil:
				want = "budget 512"
			}
			if info.ReasoningSetting() != want {
				t.Fatalf("a call of %s has reasoning %q", info.AgentID, info.ReasoningSetting())
			}
		}
		if seen["coordinator"] == 0 || seen["writer"] == 0 {
			t.Fatalf("calls per agent = %v", seen)
		}
	}
	infos, started := runReasoningMix(t, nil, nil)
	if _, ok := started[agentflow.ReasoningField]; ok {
		t.Fatalf("run.started = %+v", started)
	}
	for _, info := range infos {
		if info.Reasoning != "" {
			t.Fatalf("a call of %s has reasoning %q", info.AgentID, info.Reasoning)
		}
	}
}

// textInfoRecorder answers CompleteText from raw, noting each call's info.
type textInfoRecorder struct {
	raw   []string
	infos []runtime.CallInfo
}

func (r *textInfoRecorder) CompleteJSON(context.Context, string, string, any) error { return nil }

func (r *textInfoRecorder) CompleteText(ctx context.Context, _ string, _ string) (string, error) {
	info, _ := runtime.CallInfoFrom(ctx)
	r.infos = append(r.infos, info)
	value := r.raw[min(len(r.infos)-1, len(r.raw)-1)]
	return value, nil
}

// A repair call carries the agent's setting too, with the other call info
// kept.
func TestARepairCallKeepsTheReasoningSetting(t *testing.T) {
	completer := &textInfoRecorder{raw: []string{
		`action: delegate to writer`,
		`{"action":{"type":"delegate","delegate":{"agent_id":"writer","goal":"draft it"}}}`,
	}}
	spec := reasoningSpec(&agentflow.ReasoningSpec{Mode: "budget", BudgetTokens: 256}, nil)
	backend := agentflow.PromptBackend{Completer: completer, Workflow: spec, Agent: spec.Agents[0]}
	ctx := runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: "pid-1", AgentID: "coordinator", Step: 3})
	if _, err := backend.Generate(ctx, runtime.GenerateRequest{}); err != nil {
		t.Fatal(err)
	}
	if len(completer.infos) != 2 || !completer.infos[1].Repair {
		t.Fatalf("infos = %+v", completer.infos)
	}
	for _, info := range completer.infos {
		if info.ReasoningSetting() != "budget 256" || info.PID != "pid-1" || info.Step != 3 {
			t.Fatalf("info = %+v", info)
		}
	}
}

// Validate takes mode off without a budget and mode budget with one above
// 0, and refuses anything else.
func TestValidateChecksTheReasoningMode(t *testing.T) {
	for _, ok := range []agentflow.ReasoningSpec{{Mode: "off"}, {Mode: "budget", BudgetTokens: 512}} {
		if err := reasoningSpec(&ok, nil).Validate(); err != nil {
			t.Fatalf("%+v: %v", ok, err)
		}
	}
	for _, c := range []struct {
		spec agentflow.ReasoningSpec
		want string
	}{
		{agentflow.ReasoningSpec{Mode: "budget"}, "needs budget_tokens"},
		{agentflow.ReasoningSpec{Mode: "budget", BudgetTokens: -1}, "needs budget_tokens"},
		{agentflow.ReasoningSpec{Mode: "off", BudgetTokens: 512}, "takes no budget_tokens"},
		{agentflow.ReasoningSpec{}, "unknown reasoning mode"},
		{agentflow.ReasoningSpec{Mode: "on"}, "unknown reasoning mode"},
	} {
		err := reasoningSpec(&c.spec, nil).Validate()
		if !errors.Is(err, agentflow.ErrWorkflowSpecInvalid) || !strings.Contains(err.Error(), c.want) || !strings.Contains(err.Error(), "coordinator") {
			t.Fatalf("%+v: %v", c.spec, err)
		}
	}
}

// The Ch 12 harness's --ak reasoning=off or reasoning=budget:N sets every
// agent of the terminal-bench workflow to that setting
// (bench/harbor/aos_agent.py); the spec it sends validates.
func TestTheTerminalBenchWorkflowTakesAReasoningSetting(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "workflows", "terminal-bench.json"))
	if err != nil {
		t.Fatal(err)
	}
	var spec agentflow.WorkflowSpec
	if err := json.Unmarshal([]byte(strings.ReplaceAll(string(raw), "__WORKDIR__", "/app")), &spec); err != nil {
		t.Fatal(err)
	}
	if err := spec.Validate(); err != nil {
		t.Fatalf("as it is: %v", err)
	}
	for _, setting := range []agentflow.ReasoningSpec{{Mode: "off"}, {Mode: "budget", BudgetTokens: 512}} {
		for i := range spec.Agents {
			spec.Agents[i].Reasoning = &setting
		}
		if err := spec.Validate(); err != nil {
			t.Fatalf("with reasoning %+v: %v", setting, err)
		}
	}
}
