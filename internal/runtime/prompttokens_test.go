package runtime_test

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"

	"aos/internal/kernel"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// overflowError is a server's refusal of a prompt over its context window,
// in the words Ch 15's seq 46 got.
type overflowError struct{ tokens, window int }

func (e *overflowError) Error() string {
	return fmt.Sprintf("400 Bad Request: invalid_request_error: request exceeds the context window: prompt (%d tokens) "+
		"leaves no room to answer in the context (%d); requests are never truncated", e.tokens, e.window)
}
func (e *overflowError) Temporary() bool         { return false }
func (e *overflowError) OverContextWindow() bool { return true }

// badRequestError is any other 400: final, and not about the window.
type badRequestError struct{}

func (badRequestError) Error() string {
	return "400 Bad Request: invalid_request_error: tools[0] has no name"
}
func (badRequestError) Temporary() bool { return false }

// tokenCall is one call a tokenServer got.
type tokenCall struct {
	bytes, tokens int
	history       []runtime.Message
	err           error
	reason        string // runtime.CallInfo.Reason
}

// tokenServer is a model server that counts a prompt's tokens at
// bytesPerToken over the whole prompt: the system prompt and tools
// (overhead) and the history. It refuses a prompt over window, reports
// report(tokens) as the prompt's usage (none if report is nil), and fails
// a call with fail(call) when that is set and gives an error.
type tokenServer struct {
	overhead      int
	bytesPerToken float64
	window        int
	report        func(tokens int) int
	fail          func(call int, calls []tokenCall) error
	reply         func(call int) runtime.GenerateResult
	calls         []tokenCall
}

func (s *tokenServer) PromptBytes(request runtime.GenerateRequest) int {
	return s.overhead + chars(request.History)
}

func (s *tokenServer) Generate(ctx context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
	bytes := s.PromptBytes(request)
	tokens := int(math.Ceil(float64(bytes) / s.bytesPerToken))
	call := len(s.calls) + 1
	var err error
	if s.fail != nil {
		err = s.fail(call, s.calls)
	}
	if err == nil && tokens > s.window {
		err = &overflowError{tokens: tokens, window: s.window}
	}
	info, _ := runtime.CallInfoFrom(ctx)
	s.calls = append(s.calls, tokenCall{bytes: bytes, tokens: tokens, history: request.History, err: err, reason: info.Reason})
	if err != nil {
		return runtime.GenerateResult{}, err
	}
	if info, ok := runtime.CallInfoFrom(ctx); ok && info.Meter != nil && s.report != nil {
		reported := s.report(tokens)
		info.Meter.Add(reported)
		info.Meter.SetPrompt(reported)
	}
	return s.reply(call), nil
}

func (s *tokenServer) refused() []tokenCall {
	var out []tokenCall
	for _, call := range s.calls {
		if call.err != nil {
			out = append(out, call)
		}
	}
	return out
}

// steady is an agent that says something of about size characters each
// step and exits at its last call.
func steady(last, size int) func(int) runtime.GenerateResult {
	return func(call int) runtime.GenerateResult {
		if call >= last {
			return exitResult("done")
		}
		return markedMessage(call, size)
	}
}

func asReported(tokens int) int { return tokens }

func eventsOf(t *testing.T, k *kernel.Kernel, kind string) []kernel.Event {
	t.Helper()
	events, err := k.Events()
	if err != nil {
		t.Fatal(err)
	}
	var out []kernel.Event
	for _, event := range events {
		if event.Type == kind {
			out = append(out, event)
		}
	}
	return out
}

func atoi(t *testing.T, text string) int {
	t.Helper()
	n, err := strconv.Atoi(text)
	if err != nil {
		t.Fatalf("%q: %v", text, err)
	}
	return n
}

// A 20k-token window at the default ratio: the trigger is 16,000 tokens.
const testWindow = 20000

func runTokens(t *testing.T, server *tokenServer, policy runtime.CompactionPolicy, steps int) (*kernel.Kernel, runtime.RunResult) {
	t.Helper()
	k, store, process := newMemoryFixture(t)
	agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: server, MaxSteps: steps, Compaction: policy}
	result, err := agent.Run(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "go"}})
	if err != nil {
		t.Fatal(err)
	}
	return k, result
}

// Seq 46's case: a prompt at about 2.5 bytes per token, with a system
// prompt and tools the history does not count. The character trigger
// (16,000 tokens at 3 chars each, of history alone) is past the window,
// so the server refuses a call first; the token trigger, from the
// server's own count, compacts before any call reaches the window.
func TestTheUsageTriggerFiresBeforeTheWindow(t *testing.T) {
	newServer := func() *tokenServer {
		return &tokenServer{overhead: 10000, bytesPerToken: 2.5, window: testWindow, report: asReported, reply: steady(60, 2000)}
	}
	policy := runtime.ContextCompactionPolicy(testWindow, 0.8)

	old := newServer()
	oldPolicy := policy
	oldPolicy.MaxPromptTokens = 0
	_, result := runTokens(t, old, oldPolicy, 60)
	if len(old.refused()) != 1 || !strings.Contains(result.ExitStatus.Reason, "refused the call, not retried") {
		t.Fatalf("the character trigger should let the prompt reach the window: %d refused, exit %+v", len(old.refused()), result.ExitStatus)
	}

	server := newServer()
	k, result := runTokens(t, server, policy, 60)
	if result.ExitStatus.Code != 0 || len(server.refused()) != 0 {
		t.Fatalf("exit %+v with %d refused calls", result.ExitStatus, len(server.refused()))
	}
	largest := 0
	for _, call := range server.calls {
		largest = max(largest, call.tokens)
	}
	if largest > testWindow {
		t.Fatalf("a %d-token prompt was sent to a %d-token window", largest, testWindow)
	}
	handoffs, compactions := eventsOf(t, k, "memory.handoff"), eventsOf(t, k, "memory.compacted")
	if len(compactions) < 2 || len(handoffs) < 2 {
		t.Fatalf("%d handoffs, %d compactions over 60 steps", len(handoffs), len(compactions))
	}
	for _, event := range handoffs {
		// The trigger fired on an estimate past 16,000 tokens, from usage.
		if event.Data["prompt_basis"] != "usage" {
			t.Fatalf("handoff estimated from %q: %v", event.Data["prompt_basis"], event.Data)
		}
		if estimate := atoi(t, event.Data["prompt_estimate"]); estimate <= policy.MaxPromptTokens {
			t.Fatalf("handoff at an estimate of %d, under the %d trigger", estimate, policy.MaxPromptTokens)
		}
	}
	for _, event := range compactions {
		if event.Data["trigger_tokens"] != "16000" || event.Data["forced"] != "" {
			t.Fatalf("compaction data %v", event.Data)
		}
	}
	t.Logf("largest prompt %d tokens; %d compactions", largest, len(compactions))
}

// The estimate counts the whole prompt: the same history with a larger
// system prompt and tools reaches the trigger in fewer steps, and every
// compaction event's prompt bytes include them.
func TestSystemPromptAndToolBytesAreCounted(t *testing.T) {
	firstHandoff := func(overhead int) (int, kernel.Event) {
		server := &tokenServer{overhead: overhead, bytesPerToken: 2.5, window: testWindow, report: asReported, reply: steady(40, 2000)}
		k, result := runTokens(t, server, runtime.ContextCompactionPolicy(testWindow, 0.8), 40)
		if result.ExitStatus.Code != 0 || len(server.refused()) != 0 {
			t.Fatalf("overhead %d: exit %+v, %d refused", overhead, result.ExitStatus, len(server.refused()))
		}
		handoffs := eventsOf(t, k, "memory.handoff")
		if len(handoffs) == 0 {
			t.Fatalf("overhead %d: no handoff", overhead)
		}
		// The step the handoff notice went out with is the first call
		// whose history holds it.
		for i, call := range server.calls {
			for _, message := range call.history {
				if strings.Contains(message.Content, "will move to the archive") {
					return i + 1, handoffs[0]
				}
			}
		}
		t.Fatalf("overhead %d: no call carried the notice", overhead)
		return 0, kernel.Event{}
	}
	small, smallEvent := firstHandoff(1000)
	large, largeEvent := firstHandoff(20000)
	if large >= small {
		t.Fatalf("a 20,000-byte system prompt handed off at call %d, a 1,000-byte one at %d", large, small)
	}
	// The history is the same size at both handoffs' estimates; the
	// difference in prompt bytes is the overhead.
	if bytes := atoi(t, largeEvent.Data["prompt_bytes"]); bytes < 20000 {
		t.Fatalf("prompt bytes %d leave out the 20,000-byte system prompt", bytes)
	}
	if bytes := atoi(t, smallEvent.Data["prompt_bytes"]); bytes < 1000 {
		t.Fatalf("prompt bytes %d", bytes)
	}
}

// With no usage from the server, every byte counts at
// ConservativeBytesPerToken, which is fewer bytes per token than the
// server's 2.5: the trigger fires before the real prompt reaches it.
func TestWithoutUsageTheFallbackIsConservative(t *testing.T) {
	server := &tokenServer{overhead: 10000, bytesPerToken: 2.5, window: testWindow, reply: steady(40, 2000)}
	policy := runtime.ContextCompactionPolicy(testWindow, 0.8)
	k, result := runTokens(t, server, policy, 40)
	if result.ExitStatus.Code != 0 || len(server.refused()) != 0 {
		t.Fatalf("exit %+v, %d refused", result.ExitStatus, len(server.refused()))
	}
	handoffs := eventsOf(t, k, "memory.handoff")
	if len(handoffs) == 0 {
		t.Fatal("no handoff")
	}
	for _, event := range handoffs {
		bytes, estimate := atoi(t, event.Data["prompt_bytes"]), atoi(t, event.Data["prompt_estimate"])
		if event.Data["prompt_basis"] != "fallback" || estimate != int(math.Ceil(float64(bytes)/runtime.ConservativeBytesPerToken)) {
			t.Fatalf("fallback estimate %v", event.Data)
		}
		if real := int(math.Ceil(float64(bytes) / 2.5)); real > policy.MaxPromptTokens {
			t.Fatalf("the real prompt (%d tokens) passed the trigger before the fallback fired", real)
		}
	}
}

// A server whose counts run low (here, half the real count) lets a prompt
// reach the window. The refusal forces a compaction, with no handoff step,
// and the call is sent once more, smaller, as a new call; the run goes on.
func TestAnOverWindowRefusalCompactsAndRetries(t *testing.T) {
	server := &tokenServer{overhead: 10000, bytesPerToken: 2.5, window: testWindow,
		report: func(tokens int) int { return tokens / 2 }, reply: steady(50, 2000)}
	k, result := runTokens(t, server, runtime.ContextCompactionPolicy(testWindow, 0.8), 50)
	if result.ExitStatus.Code != 0 {
		t.Fatalf("exit %+v", result.ExitStatus)
	}
	forced := eventsOf(t, k, "memory.compaction_forced")
	if len(forced) == 0 || len(forced) != len(server.refused()) {
		t.Fatalf("%d forced compactions for %d refused calls", len(forced), len(server.refused()))
	}
	if !strings.Contains(forced[0].Data["error"], "exceeds the context window") || forced[0].Data["forced"] != "true" {
		t.Fatalf("forced event %v", forced[0].Data)
	}
	compactedForced := 0
	for _, event := range eventsOf(t, k, "memory.compacted") {
		if event.Data["forced"] == "true" {
			compactedForced++
			if event.Data["handoff_end"] != "" && event.Data["handoff_end"] != "forced" {
				t.Fatalf("a forced compaction waited on a handoff: %v", event.Data)
			}
		}
	}
	if compactedForced != len(forced) {
		t.Fatalf("%d forced compactions recorded, %d archived", len(forced), compactedForced)
	}
	for i, call := range server.calls {
		if call.err == nil {
			continue
		}
		retry := server.calls[i+1]
		if call.reason != "" || retry.reason != runtime.CallResend {
			t.Fatalf("call %d's reason %q, its resend's %q", i+1, call.reason, retry.reason)
		}
		if retry.err != nil || retry.bytes >= call.bytes {
			t.Fatalf("call %d (%d bytes) was refused; the retry is %d bytes, error %v", i+1, call.bytes, retry.bytes, retry.err)
		}
		notice := retry.history[len(retry.history)-1].Content
		if !strings.Contains(notice, "refused your last prompt as larger than its context window") {
			t.Fatalf("the retry's last turn is %q", notice)
		}
	}
}

// Still too big after the forced compaction: the refusal is final, as
// before, after exactly one compaction and one retry.
func TestARefusalThatStillDoesNotFitIsFinal(t *testing.T) {
	server := &tokenServer{overhead: 10000, bytesPerToken: 2.5, window: testWindow,
		report: func(tokens int) int { return tokens / 2 }, reply: steady(50, 2000)}
	server.fail = func(_ int, calls []tokenCall) error {
		// Once the window is reached, nothing fits any more.
		for _, call := range calls {
			if call.err != nil {
				return &overflowError{tokens: call.tokens, window: testWindow}
			}
		}
		return nil
	}
	k, result := runTokens(t, server, runtime.ContextCompactionPolicy(testWindow, 0.8), 50)
	if result.ExitStatus.Code == 0 || !strings.Contains(result.ExitStatus.Reason, "refused the call again after a forced compaction, not retried") {
		t.Fatalf("exit %+v", result.ExitStatus)
	}
	if forced := eventsOf(t, k, "memory.compaction_forced"); len(forced) != 1 {
		t.Fatalf("%d forced compactions", len(forced))
	}
	if refused := server.refused(); len(refused) != 2 || server.calls[len(server.calls)-2].err == nil {
		t.Fatalf("%d refused calls; want the call and its one retry", len(refused))
	}
}

// A refusal with nothing to archive (the first call) stays final as well.
func TestARefusalWithNothingToArchiveIsFinal(t *testing.T) {
	server := &tokenServer{overhead: 60000, bytesPerToken: 2.5, window: testWindow, report: asReported, reply: steady(10, 100)}
	k, result := runTokens(t, server, runtime.ContextCompactionPolicy(testWindow, 0.8), 10)
	if result.ExitStatus.Code == 0 || !strings.Contains(result.ExitStatus.Reason, "model endpoint refused the call, not retried") {
		t.Fatalf("exit %+v", result.ExitStatus)
	}
	if len(server.calls) != 1 || len(eventsOf(t, k, "memory.compacted")) != 0 {
		t.Fatalf("%d calls, %d compactions", len(server.calls), len(eventsOf(t, k, "memory.compacted")))
	}
}

// Any other final refusal is not retried, and forces nothing.
func TestOtherRefusalsAreNotRetried(t *testing.T) {
	server := &tokenServer{overhead: 1000, bytesPerToken: 2.5, window: testWindow, report: asReported, reply: steady(10, 2000),
		fail: func(call int, _ []tokenCall) error {
			if call == 3 {
				return badRequestError{}
			}
			return nil
		}}
	k, result := runTokens(t, server, runtime.ContextCompactionPolicy(testWindow, 0.8), 10)
	if !strings.Contains(result.ExitStatus.Reason, "model endpoint refused the call, not retried: 400 Bad Request: invalid_request_error: tools[0]") {
		t.Fatalf("exit %+v", result.ExitStatus)
	}
	if len(server.calls) != 3 || len(eventsOf(t, k, "memory.compaction_forced")) != 0 {
		t.Fatalf("%d calls, %d forced compactions", len(server.calls), len(eventsOf(t, k, "memory.compaction_forced")))
	}
}

// The token policy is part of what a run records, and the prompt usage
// is part of its checkpoints, so a resumed run estimates from the same
// count; a character policy records neither.
func TestPromptUsageIsCheckpointed(t *testing.T) {
	server := &tokenServer{overhead: 1000, bytesPerToken: 2.5, window: testWindow, report: asReported, reply: steady(3, 500)}
	_, result := runTokens(t, server, runtime.ContextCompactionPolicy(testWindow, 0.8), 3)
	used := result.Session.PromptUsage
	if used == nil || used.Bytes == 0 || used.Tokens == 0 {
		t.Fatalf("prompt usage %+v", used)
	}
	if final := server.calls[len(server.calls)-1]; used.Tokens != final.tokens || used.Bytes != final.bytes {
		t.Fatalf("usage %+v; the last call was %d bytes, %d tokens", used, final.bytes, final.tokens)
	}

	charServer := &tokenServer{overhead: 1000, bytesPerToken: 2.5, window: testWindow, report: asReported, reply: steady(3, 500)}
	policy := runtime.ContextCompactionPolicy(testWindow, 0.8)
	policy.MaxPromptTokens = 0
	_, result = runTokens(t, charServer, policy, 3)
	if result.Session.PromptUsage != nil {
		t.Fatalf("a character policy kept prompt usage %+v", result.Session.PromptUsage)
	}
}

func TestTokenPolicyValidation(t *testing.T) {
	policy := runtime.ContextCompactionPolicy(262144, 0.8)
	if policy.MaxPromptTokens != 209715 || policy.Effective().TargetPromptTokens != 104857 {
		t.Fatalf("policy %+v", policy.Effective())
	}
	if err := (runtime.CompactionPolicy{MaxPromptTokens: 1000, TargetPromptTokens: 1000}).Validate(10); err == nil {
		t.Fatal("a token target at the trigger has no hysteresis")
	}
}
