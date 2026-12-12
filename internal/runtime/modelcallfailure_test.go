package runtime_test

import (
	"context"
	"fmt"
	"io"
	"os"
	"syscall"
	"testing"
	"time"

	"aos/internal/runtime"
	"aos/internal/tools"
)

// statusError is a driver's error with the server's HTTP status.
type statusError struct {
	driverError
	status int
}

func (e *statusError) HTTPStatus() int { return e.status }

// Each failed model call reaches OnModelCallFailed with its attempt, status,
// kind, latency and the backoff before the next attempt (eval5 S4: the
// fault proxy's 429, 503 and stalls showed only in calls.jsonl and the kernel
// events). The one the step gives up on says so.
func TestEveryFailedModelCallIsReported(t *testing.T) {
	t.Run("retried", func(t *testing.T) {
		k, store, process := newMemoryFixture(t)
		backend := &funcBackend{fn: func(call int, _ context.Context, _ runtime.GenerateRequest) (runtime.GenerateResult, error) {
			switch call {
			case 1:
				return runtime.GenerateResult{}, &statusError{driverError{text: "429 Too Many Requests", temporary: true, wait: time.Millisecond}, 429}
			case 2:
				return runtime.GenerateResult{}, &statusError{driverError{text: "503 Service Unavailable: unavailable (injected)", temporary: true}, 503}
			case 3:
				return runtime.GenerateResult{}, fmt.Errorf("Post \"http://model/v1/chat/completions\": %w", io.EOF)
			case 4:
				return runtime.GenerateResult{}, fmt.Errorf("Post: %w", os.ErrDeadlineExceeded)
			case 5:
				return runtime.GenerateResult{}, &statusError{driverError{text: "502 Bad Gateway", temporary: true}, 502}
			}
			return exitResult("done"), nil
		}}
		var failures []runtime.ModelCallFailure
		agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend, MaxSteps: 1, BackendRetry: fastRetry}
		result, err := agent.RunWithOptions(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "goal"}}, runtime.RunOptions{
			ContinueOnToolError: true,
			OnModelCallFailed:   func(f runtime.ModelCallFailure) { failures = append(failures, f) },
		})
		if err != nil || result.ExitStatus.Reason != "done" {
			t.Fatalf("%+v %v", result.ExitStatus, err)
		}
		want := []struct {
			status int
			kind   string
		}{{429, runtime.CallFailRateLimit}, {503, runtime.CallFailServer}, {0, runtime.CallFailTimeout},
			{0, runtime.CallFailTimeout}, {502, runtime.CallFailServer}}
		if len(failures) != len(want) {
			t.Fatalf("failures: %+v", failures)
		}
		for i, f := range failures {
			if f.Attempt != i+1 || f.Status != want[i].status || f.Kind != want[i].kind || !f.Retrying || f.Backoff <= 0 || f.Latency < 0 || f.Error == "" {
				t.Errorf("failure %d: %+v, want status %d kind %s, retrying with a backoff", i, f, want[i].status, want[i].kind)
			}
		}
		if failures[0].RetryAfter != time.Millisecond || failures[0].Backoff != time.Millisecond {
			t.Errorf("the 429's wait: %+v", failures[0])
		}
		if n := len(kernelEvents(t, k, "backend.retry")); n != len(failures) {
			t.Errorf("backend.retry events %d, reports %d", n, len(failures))
		}
	})
	t.Run("given up", func(t *testing.T) {
		k, store, process := newMemoryFixture(t)
		backend := &funcBackend{fn: func(int, context.Context, runtime.GenerateRequest) (runtime.GenerateResult, error) {
			return runtime.GenerateResult{}, &statusError{driverError{text: "400 Bad Request: invalid_request_error"}, 400}
		}}
		var failures []runtime.ModelCallFailure
		agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend, MaxSteps: 1, BackendRetry: fastRetry}
		if _, err := agent.RunWithOptions(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "goal"}}, runtime.RunOptions{
			ContinueOnToolError: true,
			OnModelCallFailed:   func(f runtime.ModelCallFailure) { failures = append(failures, f) },
		}); err != nil {
			t.Fatal(err)
		}
		if len(failures) != 1 || failures[0].Retrying || failures[0].Status != 400 || failures[0].Kind != runtime.CallFailRefused || failures[0].Backoff != 0 {
			t.Fatalf("failures: %+v", failures)
		}
	})
	// A refused connection got no reply: it is retried to the policy's
	// bound (the default, 12), and the last attempt gives up.
	t.Run("connection refused", func(t *testing.T) {
		k, store, process := newMemoryFixture(t)
		backend := &funcBackend{fn: func(int, context.Context, runtime.GenerateRequest) (runtime.GenerateResult, error) {
			return runtime.GenerateResult{}, fmt.Errorf("Post: dial tcp: %w", syscall.ECONNREFUSED)
		}}
		var failures []runtime.ModelCallFailure
		agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend, MaxSteps: 1, BackendRetry: fastRetry}
		_, _ = agent.RunWithOptions(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "goal"}}, runtime.RunOptions{
			ContinueOnToolError: true,
			OnModelCallFailed:   func(f runtime.ModelCallFailure) { failures = append(failures, f) },
		})
		if len(failures) != 12 || failures[0].Kind != runtime.CallFailConnection || failures[0].Status != 0 || !failures[0].Retrying || failures[11].Retrying {
			t.Fatalf("failures: %+v", failures)
		}
	})
	t.Run("bounded", func(t *testing.T) {
		k, store, process := newMemoryFixture(t)
		long := make([]byte, 5000)
		for i := range long {
			long[i] = 'x'
		}
		backend := &funcBackend{fn: func(int, context.Context, runtime.GenerateRequest) (runtime.GenerateResult, error) {
			return runtime.GenerateResult{}, &statusError{driverError{text: string(long)}, 404}
		}}
		var failures []runtime.ModelCallFailure
		agent := &runtime.AgentRuntime{Kernel: k, Artifacts: store, Tools: tools.NewRuntime(), Backend: backend, MaxSteps: 1, BackendRetry: fastRetry}
		_, _ = agent.RunWithOptions(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "goal"}}, runtime.RunOptions{
			ContinueOnToolError: true,
			OnModelCallFailed:   func(f runtime.ModelCallFailure) { failures = append(failures, f) },
		})
		if len(failures) != 1 || len(failures[0].Error) > 300 {
			t.Fatalf("failures: %d, error %d bytes", len(failures), len(failures[0].Error))
		}
	})
}
