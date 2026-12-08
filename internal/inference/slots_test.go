package inference_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"aos/internal/inference"
	"aos/internal/runlog"
	"aos/internal/runtime"
)

const llamaTimings = `{"prompt_n":30,"prompt_ms":12.5,"predicted_n":4,"predicted_ms":20.25,"predicted_per_second":197.5}`

// slotServer answers chat calls, streamed or not, with llama.cpp's
// timings object; the first call it gets holds until release is closed.
func slotServer(t *testing.T, release chan struct{}) *httptest.Server {
	t.Helper()
	var mu sync.Mutex
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		calls++
		n := calls
		mu.Unlock()
		if n == 1 {
			<-release
		}
		usage := `{"prompt_tokens":30,"completion_tokens":4}`
		if !body.Stream {
			fmt.Fprintf(w, `{"choices":[{"message":{"content":"done"}}],"usage":%s,"timings":%s}`, usage, llamaTimings)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n")
		fmt.Fprintf(w, "data: {\"choices\":[],\"usage\":%s,\"timings\":%s}\n\n", usage, llamaTimings)
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(server.Close)
	return server
}

// With one slot, a call made while another is in flight waits here, not
// at the server: its start line, written when it is sent, records the wait
// and the call that held the slot, and its latency is the server's alone.
// The outcome keeps the server's compute timing.
func TestSlotLimiterRecordsQueueInLedger(t *testing.T) {
	for _, stream := range []bool{false, true} {
		release := make(chan struct{})
		server := slotServer(t, release)
		path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
		log, _ := runlog.Open(path)
		backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: server.URL, Model: "m", Stream: stream, Slots: inference.NewSlotLimiter(1)})
		backend.SetCallLog(log)

		var wg sync.WaitGroup
		call := func(pid string) {
			defer wg.Done()
			ctx := runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: pid, AgentID: pid})
			if text, err := backend.CompleteText(ctx, "system", "user "+pid); err != nil || text != "done" {
				t.Errorf("%s: %q %v", pid, text, err)
			}
		}
		wg.Add(1)
		go call("p1")
		// p1's start line is written once it holds the slot.
		waitFor(t, func() bool { return len(ledger(t, path)) == 1 })
		wg.Add(1)
		go call("p2")
		const held = 60 * time.Millisecond
		time.Sleep(held)
		close(release)
		wg.Wait()

		records := ledger(t, path)
		starts := map[string]inference.CallRecord{}
		outcomes := map[int]inference.CallRecord{}
		for _, r := range records {
			if r.Phase == inference.PhaseStart {
				starts[r.PID] = r
			} else {
				outcomes[r.Start] = r
			}
		}
		first, second := starts["p1"], starts["p2"]
		if first.QueuedMS == nil || *first.QueuedMS != 0 || first.QueuedBehind != 0 {
			t.Fatalf("stream %t: the first call waited: %+v", stream, first)
		}
		if second.QueuedMS == nil || *second.QueuedMS < held.Milliseconds()-10 || second.QueuedBehind != first.Seq {
			t.Fatalf("stream %t: second call queued %v behind %d, want ≥ %v behind %d", stream, second.QueuedMS, second.QueuedBehind, held, first.Seq)
		}
		if out := outcomes[second.Seq]; out.LatencyMS > held.Milliseconds()/2 {
			t.Errorf("stream %t: the queue is in the second call's latency: %d ms", stream, out.LatencyMS)
		}
		for _, r := range starts {
			want := inference.ServerTimings{PromptN: 30, PromptMS: 12.5, PredictedN: 4, PredictedMS: 20.25}
			if got := outcomes[r.Seq].Timings; got == nil || *got != want {
				t.Errorf("stream %t: timings %+v", stream, got)
			}
		}
	}
}

func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("timed out")
		}
		time.Sleep(time.Millisecond)
	}
}

// Without a limiter the ledger is as before: no queue fields, and no
// server timings even where the server sends them.
func TestNoSlotLimiterNoQueueFields(t *testing.T) {
	release := make(chan struct{})
	close(release)
	server := slotServer(t, release)
	path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
	log, _ := runlog.Open(path)
	backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: server.URL, Model: "m"})
	backend.SetCallLog(log)
	if _, err := backend.CompleteText(context.Background(), "system", "user"); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"queued_ms", "queued_behind", "timings"} {
		if bytes.Contains(raw, []byte(`"`+field+`"`)) {
			t.Errorf("ledger holds %s without a limiter", field)
		}
	}
}

// The environment sets the slot count; the backend built from it waits.
func TestSlotsFromEnvironment(t *testing.T) {
	t.Setenv(inference.SlotsEnv, "1")
	if got := inference.LoadBackendConfig(time.Minute).Slots; got != 1 {
		t.Fatalf("slots %d", got)
	}
	t.Setenv(inference.SlotsEnv, "")
	if got := inference.LoadBackendConfig(time.Minute).Slots; got != 0 {
		t.Fatalf("slots %d", got)
	}
}

// A call holds its slot through the requests it re-sends inside the call:
// a waiter's queued_ms includes the holder's failed first request, and the
// holder's outcome records how many requests it sent.
func TestSlotHeldThroughInCallResends(t *testing.T) {
	const failFor = 50 * time.Millisecond
	var mu sync.Mutex
	requests := 0
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		requests++
		n := requests
		mu.Unlock()
		if n == 1 {
			<-release
			time.Sleep(failFor)
			w.WriteHeader(http.StatusServiceUnavailable)
			fmt.Fprint(w, `{"error":{"message":"busy","type":"server_error"}}`)
			return
		}
		fmt.Fprint(w, `{"choices":[{"message":{"content":"done"}}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`)
	}))
	t.Cleanup(server.Close)
	path := filepath.Join(t.TempDir(), runlog.Dir, runlog.CallsFile)
	log, _ := runlog.Open(path)
	backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: server.URL, Model: "m", MaxRetries: 3, Slots: inference.NewSlotLimiter(1)})
	backend.SetCallLog(log)
	var wg sync.WaitGroup
	call := func(pid string) {
		defer wg.Done()
		ctx := runtime.WithCallInfo(context.Background(), runtime.CallInfo{PID: pid, AgentID: pid})
		if text, err := backend.CompleteText(ctx, "system", "user "+pid); err != nil || text != "done" {
			t.Errorf("%s: %q %v", pid, text, err)
		}
	}
	wg.Add(1)
	go call("p1")
	waitFor(t, func() bool { return len(ledger(t, path)) == 1 })
	wg.Add(1)
	go call("p2")
	close(release)
	wg.Wait()
	starts := map[string]inference.CallRecord{}
	outcomes := map[int]inference.CallRecord{}
	for _, r := range ledger(t, path) {
		if r.Phase == inference.PhaseStart {
			starts[r.PID] = r
		} else {
			outcomes[r.Start] = r
		}
	}
	first, second := starts["p1"], starts["p2"]
	if second.QueuedMS == nil || *second.QueuedMS < failFor.Milliseconds()-5 || second.QueuedBehind != first.Seq {
		t.Fatalf("second queued %v behind %d: the holder's failed request is not in it", second.QueuedMS, second.QueuedBehind)
	}
	if got := outcomes[first.Seq].Attempts; got != 2 {
		t.Errorf("holder attempts %d, want 2", got)
	}
	if got := outcomes[second.Seq].Attempts; got != 0 {
		t.Errorf("one-request call records attempts %d", got)
	}
}
