package runtime

import (
	"context"
	"fmt"
)

// CallInfo says whom a model call is for, so a backend that records its
// calls can attribute them without knowing about processes.
type CallInfo struct {
	PID     string
	AgentID string
	// Repair marks a retry that asks the model to fix a malformed reply.
	Repair bool
	// Reason says why a call is not its step's first: CallRetry,
	// CallResend or CallRepair; "" for the first. A step makes several
	// calls only for these, so a ledger can say which (Ch 16 smoke-2: one
	// step of F1's supervisor made two calls, and nothing said why).
	Reason string
	// MaxTokens, when positive, caps the completion: what is left of the
	// process's token budget.
	MaxTokens int
	// TokensLeft, when positive, is what is left of the process's token
	// budget for the step's calls, prompt and reply. A driver caps each
	// call's reply at it, less what Meter has counted this step and its
	// estimate of the prompt it is about to send, and refuses the call with
	// ErrNoReplyTokens when that leaves nothing.
	TokensLeft int
	// Meter, when set, receives the tokens each call (repairs included)
	// used, as the server reports them.
	Meter *TokenMeter
	// Step is the process's step the call belongs to (Usage.Steps), and
	// Elapsed the seconds its budget chain's top account had used when the
	// step began: the reading its budget notes came from, which a replay
	// sets its clock to.
	Step    int
	Elapsed float64
	// Run is the kernel event that started the run (run.started), if any.
	Run string
	// Reasoning is the calling agent's reasoning setting
	// (agentflow.ReasoningSpec): "" leaves the request as it was,
	// ReasoningOff asks the chat template for no thinking, and
	// ReasoningBudget bounds the thinking at ReasoningBudgetTokens.
	Reasoning             string
	ReasoningBudgetTokens int
}

// The reasoning settings an agent may have (CallInfo.Reasoning).
const (
	// ReasoningOff asks the server's chat template for no thinking
	// (chat_template_kwargs enable_thinking false).
	ReasoningOff = "off"
	// ReasoningBudget sends the agent's own reasoning_budget_tokens in
	// place of the run-wide one.
	ReasoningBudget = "budget"
)

// WithReasoning sets the call info's reasoning setting on ctx, adding call
// info if ctx has none; mode "" leaves ctx as it is. budgetTokens is read
// for ReasoningBudget only.
func WithReasoning(ctx context.Context, mode string, budgetTokens int) context.Context {
	if mode == "" {
		return ctx
	}
	info, _ := CallInfoFrom(ctx)
	info.Reasoning = mode
	info.ReasoningBudgetTokens = 0
	if mode == ReasoningBudget {
		info.ReasoningBudgetTokens = budgetTokens
	}
	return WithCallInfo(ctx, info)
}

// ReasoningSetting names the call's reasoning setting for the record:
// "off", "budget N", or "" for none.
func (info CallInfo) ReasoningSetting() string {
	if info.Reasoning == ReasoningBudget {
		return fmt.Sprintf("%s %d", ReasoningBudget, info.ReasoningBudgetTokens)
	}
	return info.Reasoning
}

type callInfoKey struct{}

// WithCallInfo attaches info to the context of a model call.
func WithCallInfo(ctx context.Context, info CallInfo) context.Context {
	return context.WithValue(ctx, callInfoKey{}, info)
}

// CallInfoFrom returns the call info attached to ctx, if any.
func CallInfoFrom(ctx context.Context) (CallInfo, bool) {
	info, ok := ctx.Value(callInfoKey{}).(CallInfo)
	return info, ok
}

type runIDKey struct{}

// WithRunID attaches the run.started event's ID to ctx, for the calls the
// run makes to name.
func WithRunID(ctx context.Context, id string) context.Context {
	return context.WithValue(ctx, runIDKey{}, id)
}

// RunIDFrom returns the run.started event's ID attached to ctx, if any.
func RunIDFrom(ctx context.Context) string {
	id, _ := ctx.Value(runIDKey{}).(string)
	return id
}

// The reasons a step makes a call after its first (CallInfo.Reason).
const (
	// CallRetry is the same request again after a failed call (backend.retry).
	CallRetry = "retry"
	// CallResend is the request again, smaller, after the server refused
	// it as over its context window and history was compacted
	// (memory.compaction_forced).
	CallResend = "resend"
	// CallRepair asks the model to fix a reply that was not a valid action.
	CallRepair = "repair"
)

// AsRepair marks ctx's call info, if any, as a repair retry.
func AsRepair(ctx context.Context) context.Context {
	info, ok := CallInfoFrom(ctx)
	if !ok {
		return ctx
	}
	info.Repair = true
	info.Reason = CallRepair
	return WithCallInfo(ctx, info)
}
