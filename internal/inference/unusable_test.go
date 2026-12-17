package inference_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/inference"
	"aos/internal/runlog"
	"aos/internal/runtime"
)

// loopLines is a reply stuck on one line, blank lines between, as seen live.
func loopLines(n int) []string {
	var out []string
	for range n {
		out = append(out, "\n<invoke_placeholder/>\n\n")
	}
	return out
}

func outcomes(t *testing.T, path string) []inference.CallRecord {
	t.Helper()
	records, err := runlog.Read[inference.CallRecord](path)
	if err != nil {
		t.Fatal(err)
	}
	var out []inference.CallRecord
	for _, record := range records {
		if record.Phase == inference.PhaseOutcome {
			out = append(out, record)
		}
	}
	return out
}

func withLedger(t *testing.T) (string, func(interface{ SetCallLog(*runlog.Log) })) {
	path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
	return path, func(backend interface{ SetCallLog(*runlog.Log) }) {
		log, err := runlog.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		backend.SetCallLog(log)
	}
}

func unusableReason(t *testing.T, err error) string {
	t.Helper()
	var unusable *runtime.UnusableReply
	if !errors.As(err, &unusable) {
		t.Fatalf("err %v, want an UnusableReply", err)
	}
	return unusable.Reason
}

var transcript = []runtime.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "u"}}

// A streamed reply that repeats one line is stopped at the limit, not read to
// max_tokens; the ledger has the text, stop_reason "repetition" and the error.
func TestAnthropicStopsAReplyRepeatingOneLine(t *testing.T) {
	s := newMessagesServer(t, func(_ int, w http.ResponseWriter) {
		events := []map[string]any{
			{"type": "message_start", "message": map[string]any{"model": "claude-sonnet-5-5", "usage": map[string]any{"input_tokens": 5}}},
			{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "text", "text": ""}},
		}
		for _, piece := range loopLines(200) {
			events = append(events, delta(0, "text_delta", "text", piece))
		}
		events = append(events, map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "max_tokens"}, "usage": map[string]any{"output_tokens": 16000}},
			map[string]any{"type": "message_stop"})
		sse(w, events...)
	})
	backend := newAnthropic(t, s, testKey(t), func(c *inference.AnthropicConfig) { c.Stream = true })
	path, attach := withLedger(t)
	attach(backend)
	reply, err := backend.CompleteMessages(context.Background(), transcript)
	if unusableReason(t, err) != runtime.ReplyRepetition {
		t.Fatalf("err %v", err)
	}
	if n := strings.Count(reply, "<invoke_placeholder/>"); n != runtime.ReplyRepeatLimit {
		t.Fatalf("read %d repeats, want the stream stopped at %d", n, runtime.ReplyRepeatLimit)
	}
	got := outcomes(t, path)
	if len(got) != 1 || got[0].StopReason != runtime.ReplyRepetition || got[0].ErrorType != "unusable_reply" || got[0].Response != reply || !strings.Contains(got[0].Error, "times in a row") {
		t.Fatalf("outcome %+v", got)
	}
}

// A reply cut off at max_tokens is an unusable reply, counted as spent, and the
// ledger says why it ended; a finished reply records its stop_reason too.
func TestAnthropicReplyCutOffAtMaxTokens(t *testing.T) {
	stops := []string{"max_tokens", "end_turn"}
	s := newMessagesServer(t, func(n int, w http.ResponseWriter) {
		json.NewEncoder(w).Encode(map[string]any{
			"type": "message", "model": "claude-sonnet-5-5", "content": []any{textBlock(`{"action":{"type":"tool","tool_call":{"name":"write_file","args":{"content":"abc`)},
			"stop_reason": stops[n-1], "usage": map[string]any{"input_tokens": 10, "output_tokens": 16000},
		})
	})
	backend := newAnthropic(t, s, testKey(t), nil)
	path, attach := withLedger(t)
	attach(backend)
	_, err := backend.CompleteMessages(context.Background(), transcript)
	if unusableReason(t, err) != runtime.ReplyMaxTokens {
		t.Fatalf("err %v", err)
	}
	if usage := backend.Usage(); usage.Requests != 1 || usage.CompletionTokens != 16000 {
		t.Fatalf("a cut-off reply is still spent: %+v", usage)
	}
	if _, err := backend.CompleteMessages(context.Background(), transcript); err != nil {
		t.Fatalf("end_turn: %v", err)
	}
	got := outcomes(t, path)
	if len(got) != 2 || got[0].StopReason != "max_tokens" || got[0].ErrorType != "unusable_reply" || got[1].StopReason != "end_turn" || got[1].Error != "" {
		t.Fatalf("outcomes %+v", got)
	}
}

// One line repeated fewer times than the limit, or a long JSON action whose
// newlines are escaped, is a reply like any other.
func TestARepeatBelowTheLimitPasses(t *testing.T) {
	text := strings.Repeat("same line\n", runtime.ReplyRepeatLimit-1) + "other\n" + strings.Repeat("same line\n", runtime.ReplyRepeatLimit-1) +
		`{"action":{"type":"tool","tool_call":{"name":"write_file","args":{"content":"` + strings.Repeat(`x\n`, 100) + `"}}}}`
	s := newMessagesServer(t, messageReply([]map[string]any{textBlock(text)}, nil))
	backend := newAnthropic(t, s, testKey(t), nil)
	if reply, err := backend.CompleteMessages(context.Background(), transcript); err != nil || reply != text {
		t.Fatalf("reply %q, err %v", reply, err)
	}
}

// The loop of session 20261216-180228-claude (seq 12): a few lines of prose,
// then a cycle of three lines, blank lines between them, 299 times over. No
// line repeats on the next, so only the cycle trips the guard, after 20 cycles
// on the stream and for a reply read whole.
func TestAReplyRepeatingACycleOfLinesIsStopped(t *testing.T) {
	const cycle = "<invoke name=\"run\">\n\n</invoke>\n\n```\n\n"
	lead := "Wait, I must return JSON only.\nI need to stick to the required format.\n\n"
	for _, stream := range []bool{true, false} {
		s := newMessagesServer(t, func(_ int, w http.ResponseWriter) {
			if !stream {
				messageReply([]map[string]any{textBlock(lead + strings.Repeat(cycle, 299))}, nil)(0, w)
				return
			}
			events := []map[string]any{
				{"type": "message_start", "message": map[string]any{"model": "claude-sonnet-5-5", "usage": map[string]any{"input_tokens": 5}}},
				{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "text", "text": ""}},
				delta(0, "text_delta", "text", lead),
			}
			for range 299 {
				events = append(events, delta(0, "text_delta", "text", cycle))
			}
			events = append(events, map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "end_turn"}, "usage": map[string]any{"output_tokens": 10227}},
				map[string]any{"type": "message_stop"})
			sse(w, events...)
		})
		backend := newAnthropic(t, s, testKey(t), func(c *inference.AnthropicConfig) { c.Stream = stream })
		reply, err := backend.CompleteMessages(context.Background(), transcript)
		var unusable *runtime.UnusableReply
		if !errors.As(err, &unusable) || unusable.Reason != runtime.ReplyRepetition || unusable.Line != "<invoke name=\"run\"> / </invoke> / ```" {
			t.Fatalf("stream=%v: err %v", stream, err)
		}
		if n := strings.Count(reply, "<invoke name="); stream && n != runtime.ReplyRepeatLimit {
			t.Fatalf("read %d cycles, want the stream stopped at %d", n, runtime.ReplyRepeatLimit)
		}
	}
}

// Text with many identical lines that is not a loop passes: a cycle repeated
// once less than the limit, and code whose closing braces and returns recur
// between lines that differ.
func TestRecurringLinesThatAreNotALoopPass(t *testing.T) {
	var code strings.Builder
	for i := range 200 {
		fmt.Fprintf(&code, "func f%d() int {\n\tif x {\n\t\treturn 0\n\t}\n\treturn %d\n}\n\n", i, i)
	}
	nested := strings.Repeat("{\n", 19) + strings.Repeat("}\n", 19)
	for _, text := range []string{
		strings.Repeat("a\nb\nc\n", runtime.ReplyRepeatLimit-1) + "d\n" + strings.Repeat("a\nb\nc\n", runtime.ReplyRepeatLimit-1),
		code.String(),
		nested,
	} {
		s := newMessagesServer(t, messageReply([]map[string]any{textBlock(text)}, nil))
		backend := newAnthropic(t, s, testKey(t), nil)
		if _, err := backend.CompleteMessages(context.Background(), transcript); err != nil {
			t.Fatalf("%.60q: %v", text, err)
		}
	}
}

// The chat-completions driver: a streamed loop is stopped, and finish_reason
// length is a cut-off reply; both say so in the ledger.
func TestVLLMUnusableReplies(t *testing.T) {
	for _, c := range []struct {
		name, stop, want string
		pieces           []string
		stream           bool
	}{
		{"stream loop", "length", runtime.ReplyRepetition, loopLines(200), true},
		{"stream cut off", "length", runtime.ReplyMaxTokens, []string{`{"action":{"type":"message","message":"a long`}, true},
		{"whole loop", "stop", runtime.ReplyRepetition, loopLines(30), false},
		{"whole cut off", "length", runtime.ReplyMaxTokens, []string{`{"action":`}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			client := &http.Client{Transport: roundTripperFunc(func(r *http.Request) (*http.Response, error) {
				if !c.stream {
					return jsonResponse(http.StatusOK, map[string]any{"choices": []map[string]any{
						{"message": map[string]any{"content": strings.Join(c.pieces, "")}, "finish_reason": c.stop}}}), nil
				}
				var body strings.Builder
				for _, piece := range c.pieces {
					chunk, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"delta": map[string]any{"content": piece}}}})
					fmt.Fprintf(&body, "data: %s\n\n", chunk)
				}
				last, _ := json.Marshal(map[string]any{"choices": []map[string]any{{"delta": map[string]any{}, "finish_reason": c.stop}}})
				fmt.Fprintf(&body, "data: %s\n\ndata: [DONE]\n\n", last)
				return &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: io.NopCloser(strings.NewReader(body.String()))}, nil
			})}
			backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: "http://vllm.example", Model: "m", Timeout: 2 * time.Second, HTTPClient: client, Stream: c.stream})
			path, attach := withLedger(t)
			attach(backend)
			reply, err := backend.CompleteMessages(context.Background(), transcript)
			if unusableReason(t, err) != c.want {
				t.Fatalf("err %v", err)
			}
			if c.want == runtime.ReplyRepetition && strings.Count(reply, "<invoke_placeholder/>") != runtime.ReplyRepeatLimit && c.stream {
				t.Fatalf("read %d repeats", strings.Count(reply, "<invoke_placeholder/>"))
			}
			want := c.stop
			if c.want == runtime.ReplyRepetition {
				want = runtime.ReplyRepetition
			}
			if got := outcomes(t, path); len(got) != 1 || got[0].StopReason != want || got[0].ErrorType != "unusable_reply" {
				t.Fatalf("outcome %+v", got)
			}
		})
	}
}

// A replay rebuilds an unusable reply from its outcome, so the replayed run
// drops it with the same notice.
func TestRecordedUnusableReplyReplaysAsOne(t *testing.T) {
	for stop, want := range map[string]string{"repetition": runtime.ReplyRepetition, "max_tokens": runtime.ReplyMaxTokens, "length": runtime.ReplyMaxTokens} {
		err := inference.RecordedCallError(inference.CallRecord{Error: "x", ErrorType: "unusable_reply", StopReason: stop, Response: strings.Join(loopLines(25), "")})
		if unusableReason(t, err) != want {
			t.Fatalf("%s: err %v", stop, err)
		}
	}
	var plain *runtime.UnusableReply
	if errors.As(inference.RecordedCallError(inference.CallRecord{Error: "boom", ErrorType: "api_error"}), &plain) {
		t.Fatal("another error replayed as an unusable reply")
	}
}
