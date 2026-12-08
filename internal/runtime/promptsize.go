package runtime

import (
	"errors"
	"fmt"
	"math"
	"strconv"

	"aos/internal/framing"
	"aos/internal/kernel"
)

// PromptSizer is a backend that can say how large the whole prompt it
// sends for a request is, in bytes: the system prompt with the tools it
// describes, the task header with the working-memory snapshot and the
// archive index, and the history. A token compaction policy counts all of
// it; without a PromptSizer it counts the history alone.
type PromptSizer interface {
	PromptBytes(request GenerateRequest) int
}

// ContextOverflow is a backend error that says whether the server refused
// the prompt as larger than the model's context window.
type ContextOverflow interface {
	OverContextWindow() bool
}

// overContextWindow reports whether err is a call the server refused as
// over its context window.
func overContextWindow(err error) bool {
	var overflow ContextOverflow
	return errors.As(err, &overflow) && overflow.OverContextWindow()
}

// ConservativeBytesPerToken is the prompt bytes per token a token policy
// assumes where the server has not counted them: below what code- and
// JSON-heavy prompts measure (seq 46 of the Ch 15 run: about 2.5), so an
// estimate errs high and compaction comes early rather than late.
const ConservativeBytesPerToken = 2.0

// PromptUsage is an answered call's prompt: the tokens its server counted
// and the bytes the backend sent (PromptSizer).
type PromptUsage struct {
	Tokens int `json:"tokens"`
	Bytes  int `json:"bytes"`
}

// stepCompaction is the compaction policy one step applies. Under a token
// policy it holds the step's prompt estimate and the history sizes, in
// characters, that the token trigger and target come to.
type stepCompaction struct {
	policy CompactionPolicy
	// tokens marks a token policy; estimate is the prompt tokens estimated
	// for the step's request, from the last call's usage ("usage") or from
	// bytes alone ("fallback"), and bytes the prompt's size.
	tokens   bool
	estimate int
	basis    string
	bytes    int
	// forced marks a compaction a refused call forced.
	forced bool
}

// describe adds the step's estimate to a compaction event's data, under a
// token policy only, so records made before it read as they did.
func (s stepCompaction) describe(data map[string]string) {
	if !s.tokens {
		return
	}
	data["prompt_estimate"] = strconv.Itoa(s.estimate)
	data["prompt_basis"] = s.basis
	data["prompt_bytes"] = strconv.Itoa(s.bytes)
	data["trigger_tokens"] = strconv.Itoa(s.policy.MaxPromptTokens)
	if s.forced {
		data["forced"] = "true"
	}
}

// stepCompaction is the policy for the step about to call the model with
// session. A character policy is the runtime's own. A token policy
// estimates the whole prompt's tokens: the last answered call's count
// (Session.PromptUsage) plus what was added since at that call's bytes per
// token, or at ConservativeBytesPerToken if that is fewer; with no count
// yet, every byte at ConservativeBytesPerToken. floor, when larger, is
// taken as the estimate. The trigger and the target, in tokens, become the
// history sizes in characters they come to at that rate, so the cut, the
// handoff and its bounds work as they do for a character policy.
func (r *AgentRuntime) stepCompaction(process kernel.Process, session Session, floor int) (stepCompaction, error) {
	policy := r.compactionPolicy()
	if policy.MaxPromptTokens <= 0 {
		return stepCompaction{policy: policy}, nil
	}
	session = numberMessages(session)
	request, err := r.generateRequest(process, session)
	if err != nil {
		return stepCompaction{}, err
	}
	history := historyChars(session.Messages)
	bytes := r.promptBytes(request)
	rate := ConservativeBytesPerToken
	step := stepCompaction{policy: policy, tokens: true, basis: "fallback", bytes: bytes}
	if used := session.PromptUsage; used != nil && used.Tokens > 0 && used.Bytes > 0 {
		rate = min(float64(used.Bytes)/float64(used.Tokens), ConservativeBytesPerToken)
		step.basis = "usage"
		if bytes >= used.Bytes {
			step.estimate = used.Tokens + int(math.Ceil(float64(bytes-used.Bytes)/rate))
		}
	}
	if step.estimate == 0 {
		step.estimate = int(math.Ceil(float64(bytes) / rate))
	}
	step.estimate = max(step.estimate, floor)
	// History of size history + (tokens - estimate) * rate characters
	// makes a prompt of about tokens tokens.
	chars := func(tokens int) int {
		return max(history+int(math.Floor(float64(tokens-step.estimate)*rate)), 1)
	}
	step.policy.MaxChars = chars(policy.MaxPromptTokens)
	step.policy.TargetChars = min(chars(policy.targetPromptTokens()), step.policy.MaxChars)
	return step, nil
}

// generateRequest is the request a step sends for session: its history,
// archive refs and the working-memory snapshot its header shows.
func (r *AgentRuntime) generateRequest(process kernel.Process, session Session) (GenerateRequest, error) {
	var snapshot *WorkingMemory
	if session.MemorySnapshot != "" {
		memory, err := r.readWorkingMemory(session.MemorySnapshot)
		if err != nil {
			return GenerateRequest{}, err
		}
		snapshot = &memory
	}
	return GenerateRequest{
		Process:       process,
		History:       append([]Message(nil), session.Messages...),
		MemoryRefs:    append([]MemoryRef(nil), session.MemoryRefs...),
		WorkingMemory: snapshot,
	}, nil
}

// promptBytes is the size of the prompt the backend sends for request:
// all of it from a PromptSizer, else the history.
func (r *AgentRuntime) promptBytes(request GenerateRequest) int {
	if sizer, ok := r.Backend.(PromptSizer); ok {
		return sizer.PromptBytes(request)
	}
	return historyChars(request.History)
}

// forcedCompactionNotice tells the agent what a forced compaction
// archived, since it had no handoff step to save it first.
const forcedCompactionNotice = "runtime notice: The model's server refused your last prompt as larger than its context window, " +
	"so history through message %d moved to the archive (segment %s) without a handoff step. read_memory reads it back. " +
	"Update your working memory with anything from those messages you still need, with the message numbers as evidence."

// forceCompaction archives history after the server refused a call as over
// its context window, so the step can send the call once more. The
// estimate is at least the trigger, since the prompt did not fit, and the
// cut goes to the policy's target. There is no handoff step first: it would
// need the prompt the server refused. compacted is false when nothing could
// be archived (the latest turn alone is too large); the refusal then
// stands.
func (r *AgentRuntime) forceCompaction(process kernel.Process, session Session, parents []string, refused error) (Session, bool, error) {
	step, err := r.stepCompaction(process, session, r.compactionPolicy().MaxPromptTokens+1)
	if err != nil {
		return Session{}, false, err
	}
	step.forced = true
	data := map[string]string{"error": refused.Error()}
	if session.HandoffSeq != 0 {
		data["handoff_through"] = strconv.Itoa(session.HandoffSeq)
	}
	step.describe(data)
	if _, err := r.Kernel.RecordEvent(process.PID, "memory.compaction_forced", data); err != nil {
		return Session{}, false, err
	}
	archived := len(session.MemoryRefs)
	session, err = r.compactSessionMemory(process, session, parents, true, step)
	if err != nil {
		return Session{}, false, err
	}
	if len(session.MemoryRefs) == archived {
		return session, false, nil
	}
	ref := session.MemoryRefs[len(session.MemoryRefs)-1]
	session.Messages = append(session.Messages, runtimeNote("notice", framing.RuntimeNotice, fmt.Sprintf(forcedCompactionNotice, ref.ToSeq, ref.ArtifactID)))
	return numberMessages(session), true, nil
}
