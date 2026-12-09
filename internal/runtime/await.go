package runtime

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"aos/internal/kernel"
	"aos/internal/tools"
)

// AwaitAgentsTool waits for async children (spawn_agent with async=true).
const AwaitAgentsTool = "await_agents"

// DelegateRunning is an async child's state when spawn_agent returns.
const DelegateRunning = "running"

// Await modes: AwaitAll returns once every named child has ended, AwaitAny
// once at least one has (with every one that has by then).
const (
	AwaitAll = "all"
	AwaitAny = "any"
)

// AwaitHandler waits for parent's async children pids, as mode says, and
// returns the ones that have ended, in the order named. A child it has
// returned once is returned again by a later wait naming it.
type AwaitHandler func(ctx context.Context, parent kernel.Process, pids []string, mode string) ([]DelegateResult, error)

// EngineTool is a tool the engine answers for process.
type EngineTool func(ctx context.Context, process kernel.Process, call ToolCall) (tools.Result, error)

// ErrAwait is a wait that cannot be answered: a pid that is not an async
// child of the caller, or no pids.
var ErrAwait = errors.New("await_agents refused")

// awaitResult is one ended child as await_agents reports it.
type awaitResult struct {
	AgentID   string `json:"agent_id"`
	PID       string `json:"pid"`
	Code      int    `json:"code"`
	Reason    string `json:"reason,omitempty"`
	Retryable bool   `json:"retryable,omitempty"`
	Status    string `json:"status,omitempty"`
	Question  string `json:"question,omitempty"`
	Summary   string `json:"summary,omitempty"`
	ResultID  string `json:"result_id,omitempty"`
	PatchID   string `json:"patch_id,omitempty"`
}

func (r *AgentRuntime) awaitAgents(ctx context.Context, process kernel.Process, call ToolCall) (tools.Result, error) {
	if !r.Async || r.AwaitHandler == nil {
		return tools.Result{}, fmt.Errorf("%w: async children are off in this workflow (no max_parallel)", ErrAwait)
	}
	var pids []string
	for _, pid := range strings.Split(call.Args["pids"], ",") {
		if pid = strings.TrimSpace(pid); pid != "" {
			pids = append(pids, pid)
		}
	}
	if len(pids) == 0 {
		return tools.Result{}, fmt.Errorf("%w: give pids, the comma-separated pids spawn_agent returned", ErrAwait)
	}
	mode := strings.TrimSpace(call.Args["mode"])
	if mode == "" {
		mode = AwaitAll
	}
	if mode != AwaitAll && mode != AwaitAny {
		return tools.Result{}, fmt.Errorf("%w: mode is %q or %q, not %q", ErrAwait, AwaitAll, AwaitAny, mode)
	}
	results, err := r.AwaitHandler(ctx, process, pids, mode)
	if err != nil {
		return tools.Result{}, err
	}
	ended := map[string]bool{}
	out := make([]awaitResult, 0, len(results))
	for _, result := range results {
		ended[result.PID] = true
		out = append(out, awaitResult{
			AgentID: result.AgentID, PID: result.PID,
			Code: result.ExitStatus.Code, Reason: result.ExitStatus.Reason, Retryable: result.ExitStatus.Retryable,
			Status: result.Status, Question: result.Question,
			Summary: result.Summary, ResultID: result.ResultID, PatchID: result.PatchID,
		})
	}
	var done, running []string
	for _, pid := range pids {
		if ended[pid] {
			done = append(done, pid)
		} else {
			running = append(running, pid)
		}
	}
	data, err := json.Marshal(out)
	if err != nil {
		return tools.Result{}, err
	}
	output := map[string]string{
		"mode":    mode,
		"done":    strings.Join(done, ","),
		"results": string(data),
	}
	if len(running) > 0 {
		output["running"] = strings.Join(running, ",")
	}
	return tools.Result{Tool: call.Name, Summary: fmt.Sprintf("awaited agents: %d ended, %d running", len(done), len(running)), Output: output}, nil
}
