package inference_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"aos/internal/inference"
	"aos/internal/runtime"
)

// The chat driver reports the call's prompt tokens to the meter, for a
// token compaction policy; a repair's prompt (the reply and the
// correction appended) is not the step's prompt, so it is not reported.
func TestTheMeterGetsTheCallsPromptTokens(t *testing.T) {
	server := &chatReplyServer{content: "ok", usage: map[string]any{"prompt_tokens": 1234, "completion_tokens": 10}}
	srv := httptest.NewServer(server)
	defer srv.Close()
	backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: srv.URL, Model: "m"})
	meter := &runtime.TokenMeter{}
	ctx := runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: "p", Meter: meter})
	if _, err := backend.CompleteMessages(ctx, []runtime.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	if meter.Prompt() != 1234 || meter.Total() != 1244 {
		t.Fatalf("meter prompt %d, total %d", meter.Prompt(), meter.Total())
	}
	repair := &runtime.TokenMeter{}
	if _, err := backend.CompleteMessages(runtime.AsRepair(runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: "p", Meter: repair})), []runtime.Message{{Role: "user", Content: "go"}}); err != nil {
		t.Fatal(err)
	}
	if repair.Prompt() != 0 || repair.Total() != 1244 {
		t.Fatalf("repair meter prompt %d, total %d", repair.Prompt(), repair.Total())
	}
}

// A refusal over the context window says so (runtime.ContextOverflow),
// live and as a replay rebuilds it from the ledger, so a replay forces the
// compaction the run forced. Any other 400 does not.
func TestAnOverWindowRefusalIsKnownLiveAndOnReplay(t *testing.T) {
	refuse := func(message string) error {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"type":"invalid_request_error","message":"` + message + `"}}`))
		}))
		defer srv.Close()
		backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: srv.URL, Model: "m"})
		_, err := backend.CompleteMessages(context.Background(), []runtime.Message{{Role: "user", Content: "go"}})
		return err
	}
	type overflow interface{ OverContextWindow() bool }
	over := func(err error) bool {
		var o overflow
		return errors.As(err, &o) && o.OverContextWindow()
	}
	window := refuse("request exceeds the context window: prompt (262846 tokens) leaves no room to answer in the context (262144); requests are never truncated")
	other := refuse("tools[0] has no name")
	if !over(window) || over(other) {
		t.Fatalf("over the window: %v (%v); other: %v (%v)", over(window), window, over(other), other)
	}
	var final runtime.BackendError
	if !errors.As(window, &final) || final.Temporary() {
		t.Fatalf("an over-window refusal should be final: %v", window)
	}
	recorded := inference.RecordedCallError(inference.CallRecord{Error: window.Error(), ErrorStatus: 400, ErrorType: "invalid_request_error", ErrorFinal: true})
	if !over(recorded) {
		t.Fatalf("the replayed refusal %v is not over the window", recorded)
	}
	if over(inference.RecordedCallError(inference.CallRecord{Error: other.Error(), ErrorStatus: 400, ErrorType: "invalid_request_error", ErrorFinal: true})) {
		t.Fatal("a replayed other 400 reads as over the window")
	}
}
