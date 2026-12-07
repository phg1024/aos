package inference_test

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"aos/internal/inference"
	"aos/internal/runlog"
)

// A chat call records the server's reasoning count where usage carries
// completion_tokens_details.reasoning_tokens, zero included, streamed or
// not; where usage has none, the record has none.
func TestChatCallsRecordReasoningTokens(t *testing.T) {
	zero, three := 0, 3
	for _, c := range []struct {
		name   string
		stream bool
		sent   *int
	}{
		{"streamed", true, &three},
		{"whole", false, &three},
		{"zero", false, &zero},
		{"none", true, nil},
	} {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			usage := map[string]any{"prompt_tokens": 30, "completion_tokens": 4}
			if c.sent != nil {
				usage["completion_tokens_details"] = map[string]any{"reasoning_tokens": *c.sent}
			}
			if !c.stream {
				_ = json.NewEncoder(w).Encode(map[string]any{"choices": []map[string]any{{"message": map[string]any{"content": "done"}}}, "usage": usage})
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			for _, v := range []any{
				map[string]any{"choices": []map[string]any{{"delta": map[string]any{"content": "done"}}}},
				map[string]any{"choices": []map[string]any{}, "usage": usage},
			} {
				data, _ := json.Marshal(v)
				fmt.Fprintf(w, "data: %s\n\n", data)
			}
			fmt.Fprint(w, "data: [DONE]\n\n")
		}))
		path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
		log, _ := runlog.Open(path)
		backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: server.URL, Model: "m", Stream: c.stream})
		backend.SetCallLog(log)
		_, err := backend.CompleteText(context.Background(), "system", "user")
		server.Close()
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		got := ledger(t, path)[1].ReasoningTokens
		switch {
		case c.sent == nil && got != nil:
			t.Errorf("%s: recorded %d reasoning tokens the server never sent", c.name, *got)
		case c.sent != nil && (got == nil || *got != *c.sent):
			t.Errorf("%s: recorded %v, want %d", c.name, got, *c.sent)
		}
	}
}
