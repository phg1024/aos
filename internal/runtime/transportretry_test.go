package runtime_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"aos/internal/inference"
	"aos/internal/runtime"
	"aos/internal/tools"
)

// exitReply is a chat-completions reply whose content is an exit action.
const exitReply = `{"choices":[{"message":{"role":"assistant","content":"{\"action\":\"exit\",\"code\":0,\"reason\":\"done\"}"}}]}`

func transportAgent(t *testing.T, baseURL string, policy runtime.BackendRetryPolicy) (*runtime.AgentRuntime, string, *[]runtime.ModelCallFailure, runtime.RunOptions) {
	t.Helper()
	k, store, process := newMemoryFixture(t)
	backend := inference.NewVLLMBackend(inference.VLLMConfig{BaseURL: baseURL, Model: "m", Timeout: 30 * time.Second})
	agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend, MaxSteps: 1, BackendRetry: policy}
	failures := &[]runtime.ModelCallFailure{}
	options := runtime.RunOptions{
		ContinueOnToolError: true,
		OnModelCallFailed:   func(f runtime.ModelCallFailure) { *failures = append(*failures, f) },
	}
	return agent, process.PID, failures, options
}

// A server that closes the connection without replying, then answers: the
// step retries the call through the real HTTP client and goes on.
func TestAConnectionClosedWithNoReplyIsRetried(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				conn.Close()
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, exitReply)
	}))
	defer server.Close()
	agent, pid, failures, options := transportAgent(t, server.URL, fastRetry)
	result, err := agent.RunWithOptions(context.Background(), pid, []runtime.Message{{Role: "user", Content: "goal"}}, options)
	if err != nil || result.ExitStatus.Code != 0 || result.ExitStatus.Reason != "done" {
		t.Fatalf("%+v %v", result.ExitStatus, err)
	}
	if calls.Load() != 2 || len(*failures) != 1 {
		t.Fatalf("calls %d, failures %+v", calls.Load(), *failures)
	}
	if f := (*failures)[0]; f.Kind != runtime.CallFailTimeout || f.Status != 0 || !f.Retrying || f.Backoff <= 0 {
		t.Fatalf("%+v", f)
	}
	if n := len(kernelEvents(t, agent.Kernel, "backend.retry")); n != 1 {
		t.Fatalf("backend.retry events %d", n)
	}
}

// A refused connection is retried up to the policy's bound; the last
// attempt gives up (retrying=false) and the step exits as when retries run
// out, not as a refusal.
func TestARefusedConnectionIsRetriedToTheBound(t *testing.T) {
	server := httptest.NewServer(http.NotFoundHandler())
	baseURL := server.URL
	server.Close()
	policy := fastRetry
	policy.Attempts = 4
	agent, pid, failures, options := transportAgent(t, baseURL, policy)
	result, err := agent.RunWithOptions(context.Background(), pid, []runtime.Message{{Role: "user", Content: "goal"}}, options)
	if err != nil {
		t.Fatal(err)
	}
	if len(*failures) != 4 {
		t.Fatalf("failures %+v", *failures)
	}
	for i, f := range *failures {
		last := i == 3
		if f.Attempt != i+1 || f.Kind != runtime.CallFailConnection || f.Retrying == last || (f.Backoff > 0) == last {
			t.Errorf("attempt %d: %+v", i+1, f)
		}
	}
	if n := len(kernelEvents(t, agent.Kernel, "backend.retry")); n != 3 {
		t.Errorf("backend.retry events %d", n)
	}
	if !strings.Contains(result.ExitStatus.Reason, "failed 4 times in a row") || strings.Contains(result.ExitStatus.Reason, "refused the call") {
		t.Errorf("exit %+v", result.ExitStatus)
	}
}

// The caller's own context ending, by cancellation or its deadline, is not
// retried: one call, no retry, no failure report.
func TestTheCallersContextEndingIsNotRetried(t *testing.T) {
	for _, mode := range []string{"cancelled", "deadline"} {
		t.Run(mode, func(t *testing.T) {
			var calls atomic.Int32
			arrived := make(chan struct{}, 4)
			release := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				arrived <- struct{}{}
				select {
				case <-r.Context().Done():
				case <-release:
				}
			}))
			defer server.Close()
			defer close(release)
			agent, pid, failures, options := transportAgent(t, server.URL, fastRetry)
			ctx, cancel := context.WithCancel(context.Background())
			if mode == "deadline" {
				ctx, cancel = context.WithTimeout(context.Background(), 300*time.Millisecond)
			} else {
				go func() { <-arrived; cancel() }()
			}
			defer cancel()
			result, err := agent.RunWithOptions(ctx, pid, []runtime.Message{{Role: "user", Content: "goal"}}, options)
			if err != nil && !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
				t.Fatalf("%+v %v", result.ExitStatus, err)
			}
			if calls.Load() != 1 || len(*failures) != 0 {
				t.Fatalf("calls %d, failures %+v", calls.Load(), *failures)
			}
			if n := len(kernelEvents(t, agent.Kernel, "backend.retry")); n != 0 {
				t.Fatalf("backend.retry events %d", n)
			}
		})
	}
}
