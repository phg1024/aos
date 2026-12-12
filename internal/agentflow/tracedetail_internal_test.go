package agentflow

import (
	"strings"
	"testing"
	"time"

	"aos/internal/runtime"
	"aos/internal/tools"
)

// A run's tool_result line names the artifact with the whole result and
// shows the exit code and the end of each stream, bounded; before, the
// first three keys in order (command, confinement, exit_code) left no output.
func TestToolResultTraceShowsOutputAndArtifact(t *testing.T) {
	stdout := strings.Repeat("line of build output\n", 40) + "PASS: 21 passed in 3.2s\n"
	result := tools.Result{Tool: "run", Output: map[string]string{
		"command": "pytest -q", "stdout": stdout, "stderr": "", "exit_code": "0",
		"confinement": "sandbox", "timeout": "5m0s", "timeout_bound": "5m0s",
	}}
	line := formatToolResult(result, "art-000042")
	for _, want := range []string{"run artifact=art-000042 exit_code=0 stdout=...", "PASS: 21 passed in 3.2s stderr= "} {
		if !strings.Contains(line, want) {
			t.Errorf("missing %q in %s", want, line)
		}
	}
	if strings.Contains(line, "pytest -q") {
		t.Errorf("the command is the tool_call line's: %s", line)
	}
	if len(line) > 600 {
		t.Errorf("%d bytes: %s", len(line), line)
	}
	// Without an artifact (a caller that has none) and without output.
	if got := formatToolResult(tools.Result{Tool: "read_file", Summary: "read 3 lines"}, ""); got != "read_file read 3 lines" {
		t.Errorf("summary only: %q", got)
	}
}

func TestTraceTailCutsOnARuneBoundary(t *testing.T) {
	value := strings.Repeat("é", 200)
	got := traceTail(value)
	if !strings.HasPrefix(got, "...") || len(got) > toolResultExcerpt || !strings.HasSuffix(got, "é") || strings.ContainsRune(got, '�') {
		t.Fatalf("%q", got)
	}
}

func TestModelCallFailureTraceLine(t *testing.T) {
	retried := FormatModelCallFailure(runtime.ModelCallFailure{Attempt: 2, Status: 503, Kind: runtime.CallFailServer,
		Error: "503 Service Unavailable", Latency: 120 * time.Millisecond, Retrying: true, Backoff: 2 * time.Second})
	if want := `attempt=2 status=503 kind=server_error latency=120ms backoff=2s retrying=true error="503 Service Unavailable"`; retried != want {
		t.Errorf("got  %s\nwant %s", retried, want)
	}
	stall := FormatModelCallFailure(runtime.ModelCallFailure{Attempt: 12, Kind: runtime.CallFailTimeout, Error: "EOF", Latency: 45 * time.Second})
	if want := `attempt=12 status=none kind=timeout_or_stall latency=45s retrying=false error="EOF"`; stall != want {
		t.Errorf("got  %s\nwant %s", stall, want)
	}
	limited := FormatModelCallFailure(runtime.ModelCallFailure{Attempt: 1, Status: 429, Kind: runtime.CallFailRateLimit, Error: "429",
		RetryAfter: time.Second, Retrying: true, Backoff: time.Second})
	if !strings.Contains(limited, "retry_after=1s backoff=1s retrying=true") {
		t.Errorf("%s", limited)
	}
}
