package inference_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"aos/internal/inference"
	"aos/internal/runlog"
)

const (
	beforeFirstToken = 80 * time.Millisecond
	afterFirstToken  = 40 * time.Millisecond
)

// checkTiming: a streamed call's first token came after the server's
// pause and before the call ended; a call not streamed has none. Either
// way the server's timing headers are kept as sent.
func checkTiming(t *testing.T, outcome inference.CallRecord, streamed bool, header, value string) {
	t.Helper()
	if outcome.Phase != inference.PhaseOutcome || outcome.Error != "" {
		t.Fatalf("outcome %+v", outcome)
	}
	if !streamed {
		if outcome.FirstTokenMS != nil {
			t.Errorf("a call not streamed has a first token at %d ms", *outcome.FirstTokenMS)
		}
	} else if ttft := outcome.FirstTokenMS; ttft == nil {
		t.Errorf("a streamed call has no first token")
	} else if *ttft < beforeFirstToken.Milliseconds() || *ttft > outcome.LatencyMS || outcome.LatencyMS-*ttft < afterFirstToken.Milliseconds()-5 {
		t.Errorf("first token at %d ms of %d", *ttft, outcome.LatencyMS)
	}
	if got := outcome.ServerTiming[header]; got != value || len(outcome.ServerTiming) != 1 {
		t.Errorf("server timing %v, want %s: %s", outcome.ServerTiming, header, value)
	}
}

func TestChatCallsRecordFirstTokenAndServerTiming(t *testing.T) {
	for _, stream := range []bool{true, false} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var body struct {
				Stream bool `json:"stream"`
			}
			_ = json.NewDecoder(r.Body).Decode(&body)
			usage := map[string]any{"prompt_tokens": 30, "completion_tokens": 4}
			if !body.Stream {
				w.Header().Set("Openai-Processing-Ms", "42")
				_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": map[string]any{"content": "done"}}}, "usage": usage})
				return
			}
			w.Header().Set("Server-Timing", "queue;dur=3, prefill;dur=70")
			w.Header().Set("Content-Type", "text/event-stream")
			chunk := func(v any) {
				data, _ := json.Marshal(v)
				fmt.Fprintf(w, "data: %s\n\n", data)
				w.(http.Flusher).Flush()
			}
			// A role-only chunk is not a token.
			chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"role": "assistant"}}}})
			time.Sleep(beforeFirstToken)
			chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"content": "do"}}}})
			time.Sleep(afterFirstToken)
			chunk(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"content": "ne"}}}})
			chunk(map[string]any{"choices": []map[string]any{}, "usage": usage})
			fmt.Fprint(w, "data: [DONE]\n\n")
		}))
		path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
		log, _ := runlog.Open(path)
		backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: server.URL, Model: "m", Stream: stream})
		backend.SetCallLog(log)
		text, err := backend.CompleteText(context.Background(), "system", "user")
		server.Close()
		if err != nil || text != "done" {
			t.Fatalf("stream %t: %q, %v", stream, text, err)
		}
		header, value := "Openai-Processing-Ms", "42"
		if stream {
			header, value = "Server-Timing", "queue;dur=3, prefill;dur=70"
		}
		checkTiming(t, ledger(t, path)[1], stream, header, value)
	}
}

func TestAnthropicCallsRecordFirstTokenAndServerTiming(t *testing.T) {
	for _, stream := range []bool{true, false} {
		s := newMessagesServer(t, func(_ int, w http.ResponseWriter) {
			w.Header().Set("Server-Timing", "upstream;dur=118")
			if !stream {
				messageReply([]map[string]any{textBlock("done")}, map[string]any{"input_tokens": 10, "output_tokens": 2})(0, w)
				return
			}
			sse(w, map[string]any{"type": "message_start", "message": map[string]any{"model": "claude-sonnet-5-5", "usage": map[string]any{"input_tokens": 10, "output_tokens": 1}}},
				map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "text", "text": ""}})
			w.(http.Flusher).Flush()
			time.Sleep(beforeFirstToken)
			sse(w, delta(0, "text_delta", "text", "do"))
			w.(http.Flusher).Flush()
			time.Sleep(afterFirstToken)
			sse(w, delta(0, "text_delta", "text", "ne"),
				map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "end_turn"}, "usage": map[string]any{"output_tokens": 2}},
				map[string]any{"type": "message_stop"})
		})
		backend := newAnthropic(t, s, testKey(t), func(c *inference.AnthropicConfig) { c.Stream = stream })
		path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
		log, _ := runlog.Open(path)
		backend.SetCallLog(log)
		text, err := backend.CompleteText(context.Background(), "system", "user")
		if err != nil || text != "done" {
			t.Fatalf("stream %t: %q, %v", stream, text, err)
		}
		checkTiming(t, ledger(t, path)[1], stream, "Server-Timing", "upstream;dur=118")
	}
}
