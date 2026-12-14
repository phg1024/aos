package inspect

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"aos/internal/agentflow"
	"aos/internal/artifact"
	"aos/internal/inference"
	"aos/internal/kernel"
	"aos/internal/lease"
	"aos/internal/runlog"
	"aos/internal/runtime"
	"aos/internal/tools"
	"aos/internal/workflow"
)

// buildState lays down a small run by hand: a root with two children, one
// exited with checkpoints and one still running, a verdict, two model
// calls and three trace records.
func buildState(t *testing.T) string {
	t.Helper()
	stateDir := t.TempDir()
	k, err := kernel.New(filepath.Join(stateDir, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := artifact.New(filepath.Join(stateDir, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	must := func(_ any, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	root, err := k.Spawn(kernel.ProcessSpec{Role: "workflow:demo"})
	must(root, err)
	done, err := k.Spawn(kernel.ProcessSpec{ParentPID: root.PID, Role: "agent:writer", Metadata: map[string]string{"agent_id": "writer"}})
	must(done, err)
	running, err := k.Spawn(kernel.ProcessSpec{ParentPID: root.PID, Role: "agent:checker", Metadata: map[string]string{"agent_id": "checker"}})
	must(running, err)
	must(k.Transition(running.PID, kernel.StateRunning))
	first, err := store.CreateJSON("checkpoint", done.PID, map[string]string{"step": "1"}, nil, nil)
	must(first, err)
	second, err := store.CreateJSON("checkpoint", done.PID, map[string]string{"step": "2"}, []string{first.ID}, nil)
	must(second, err)
	must(k.Exit(done.PID, kernel.ExitStatus{Code: 0, Reason: "wrote it", Origin: kernel.ExitOriginAgent}))
	must(store.CreateJSON("verification", root.PID, agentflow.Verdict{Policy: workflow.VerificationRequired, Verifier: "checker", Status: agentflow.VerdictMissing, Reason: "no verifier run"}, nil, nil))

	leases, err := lease.New(filepath.Join(stateDir, "leases"), k)
	must(leases, err)
	must(leases.Acquire("src/main.go", running.PID, time.Hour))
	must(leases.Acquire("notes.md", done.PID, time.Hour)) // free: its owner has exited

	calls, err := runlog.Open(runlog.Path(stateDir, runlog.CallsFile))
	must(calls, err)
	for i, call := range []inference.CallRecord{
		{PID: done.PID, AgentID: "writer", PromptTokens: 100, CachedTokens: 40, CompletionTokens: 7, LatencyMS: 1200},
		{PID: done.PID, AgentID: "writer", Repair: true, PromptTokens: 30, CompletionTokens: 3, LatencyMS: 300},
		{PID: running.PID, AgentID: "checker", Error: "timeout", LatencyMS: 5000},
	} {
		must(calls.Append(func(seq int) any { call.Seq = seq; call.Time = time.Unix(int64(i), 0); return call }))
	}
	trace, err := runlog.Open(runlog.Path(stateDir, runlog.TraceFile))
	must(trace, err)
	sink := agentflow.TraceToLog(trace)
	sink(agentflow.TraceEvent{AgentID: "writer", PID: done.PID, Kind: "start", Detail: "draft", KernelEvent: "evt-000002"})
	sink(agentflow.TraceEvent{AgentID: "writer", PID: done.PID, Kind: "exit", Detail: "code=0"})
	sink(agentflow.TraceEvent{AgentID: "checker", PID: running.PID, Kind: "start", Detail: "check"})
	return stateDir
}

func TestLoad(t *testing.T) {
	report, err := Load(buildState(t), 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(report.Processes) != 3 || report.Processes[0].Depth != 0 || report.Processes[1].AgentID != "writer" || report.Processes[2].AgentID != "checker" || report.Processes[2].Depth != 1 {
		t.Fatalf("processes = %+v", report.Processes)
	}
	writer := report.Processes[1]
	if writer.State != "exited" || writer.Exit.Reason != "wrote it" || writer.LatestCheckpoint != "art-000002" {
		t.Fatalf("writer = %+v", writer)
	}
	if strings.Join(report.NotExited, ",") != "pid-000001,pid-000003" {
		t.Fatalf("not exited = %v", report.NotExited)
	}
	if report.Verification == nil || report.Verification.Status != agentflow.VerdictMissing {
		t.Fatalf("verification = %+v", report.Verification)
	}
	want := Usage{Calls: 3, Repairs: 1, Errors: 1, PromptTokens: 130, CachedTokens: 40, CompletionTokens: 10, LatencyMS: 6500}
	if report.TotalUsage != want {
		t.Fatalf("total = %+v", report.TotalUsage)
	}
	if len(report.Usage) != 2 || report.Usage[0].Calls != 2 || report.Usage[1].Errors != 1 {
		t.Fatalf("per process = %+v", report.Usage)
	}
	if len(report.Leases) != 1 || report.Leases[0].Resource != "src/main.go" || report.Leases[0].OwnerPID != "pid-000003" || report.RunActive {
		t.Fatalf("leases = %+v, run active = %v", report.Leases, report.RunActive)
	}
	if report.TraceCount != 3 || len(report.TraceTail) != 2 || report.TraceTail[0].Seq != 2 {
		t.Fatalf("trace tail = %+v of %d", report.TraceTail, report.TraceCount)
	}
}

// usage.gpu_seconds is the runtime's record of how long each process's run calls
// held the cards: results, errors and cancellations alike, and nothing else.
func TestLoadShowsGPUSeconds(t *testing.T) {
	stateDir := buildState(t)
	store, err := artifact.New(filepath.Join(stateDir, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	for _, record := range []struct {
		kind, pid, tool string
		gpuMS           int64
	}{
		{"tool_result", "pid-000002", "run", 1500},
		{"tool_error", "pid-000002", "run", 500},
		{runtime.ToolCancelledType, "pid-000003", "run", 250},
		{"tool_result", "pid-000003", "run", 0},          // had no card
		{"tool_result", "pid-000003", "read_file", 9000}, // not a run
		{"published.gpu", "pid-000003", "run", 9000},     // a model's words
	} {
		payload := map[string]any{"tool": record.tool, "timing": tools.RunTiming{ExecMS: 9000, GPUMS: record.gpuMS}}
		if _, err := store.CreateJSON(record.kind, record.pid, payload, nil, map[string]string{"tool": record.tool}); err != nil {
			t.Fatal(err)
		}
	}
	report, err := Load(stateDir, 2)
	if err != nil {
		t.Fatal(err)
	}
	if report.TotalUsage.GPUSeconds != 2.25 || len(report.Usage) != 2 || report.Usage[0].GPUSeconds != 2 || report.Usage[1].GPUSeconds != 0.25 {
		t.Fatalf("total %+v, per process %+v", report.TotalUsage, report.Usage)
	}
	var out bytes.Buffer
	if err := json.NewEncoder(&out).Encode(report); err != nil || !strings.Contains(out.String(), `"total_usage":{`) || !strings.Contains(out.String(), `"gpu_seconds":2.25`) {
		t.Fatalf("json: %v %s", err, out.String())
	}
}

func TestLoadNegativeTailKeepsEverything(t *testing.T) {
	report, err := Load(buildState(t), -1)
	if err != nil {
		t.Fatal(err)
	}
	if len(report.TraceTail) != 3 || report.TraceTail[0].KernelEvent != "evt-000002" {
		t.Fatalf("trace = %+v", report.TraceTail)
	}
}

func TestLoadRejectsNonStateDir(t *testing.T) {
	if _, err := Load(t.TempDir(), 10); err == nil || !strings.Contains(err.Error(), "not an aos state directory") {
		t.Fatalf("err = %v", err)
	}
}

func TestWriters(t *testing.T) {
	report, err := Load(buildState(t), 10)
	if err != nil {
		t.Fatal(err)
	}
	var text bytes.Buffer
	report.WriteText(&text)
	for _, want := range []string{"pid-000002 writer  exited  code=0 origin=agent \"wrote it\"  checkpoint art-000002", "not exited (no exit record): pid-000001, pid-000003", "verification (required", "total", "calls=3", "[evt-000002]", "2 orphaned (run aos reap", "src/main.go  pid-000003  token=1"} {
		if !strings.Contains(text.String(), want) {
			t.Fatalf("text output lacks %q:\n%s", want, text.String())
		}
	}
	var encoded bytes.Buffer
	if err := report.WriteJSON(&encoded); err != nil {
		t.Fatal(err)
	}
	var decoded Report
	if err := json.Unmarshal(encoded.Bytes(), &decoded); err != nil || decoded.TotalUsage != report.TotalUsage || len(decoded.Processes) != 3 {
		t.Fatalf("round trip: %v %+v", err, decoded)
	}
}

// Inspect lists world tool calls that started and did not finish, with
// their outcome, and names a recovered process's successor.
func TestLoadShowsCutOffCallsAndSuccessors(t *testing.T) {
	stateDir := t.TempDir()
	k, err := kernel.New(filepath.Join(stateDir, "kernel"))
	if err != nil {
		t.Fatal(err)
	}
	store, err := artifact.New(filepath.Join(stateDir, "artifacts"))
	if err != nil {
		t.Fatal(err)
	}
	must := func(_ any, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	worker, err := k.Spawn(kernel.ProcessSpec{Role: "agent:worker", Metadata: map[string]string{"agent_id": "worker"}})
	must(worker, err)
	intent := func(target string) string {
		event, err := k.RecordEvent(worker.PID, runtime.ToolStartedEvent, map[string]string{"tool": "run", "target": target})
		must(event, err)
		return event.ID
	}
	finished, cancelled, interrupted := intent("make"), intent("make test"), intent("make install")
	must(store.CreateJSON("tool_result", worker.PID, map[string]string{"tool": "run"}, nil, map[string]string{"tool": "run", "intent": finished}))
	cancel, err := store.CreateJSON(runtime.ToolCancelledType, worker.PID, map[string]string{"tool": "run"}, nil, map[string]string{"tool": "run", "intent": cancelled})
	must(cancel, err)
	open := intent("rm -rf build")
	must(k.Exit(worker.PID, kernel.ExitStatus{Code: 1, Reason: "orphaned", Retryable: true}))
	successor, err := k.Supersede(worker.PID, kernel.ProcessSpec{Role: "agent:worker", Metadata: map[string]string{"agent_id": "worker", "resumed_from": worker.PID}}, nil)
	must(successor, err)
	note, err := store.CreateJSON(runtime.ToolInterruptedType, successor.PID, map[string]string{"tool": "run"}, nil, map[string]string{"tool": "run", "intent": interrupted})
	must(note, err)

	report, err := Load(stateDir, 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(report.CutOff) != 3 {
		t.Fatalf("cut-off calls = %+v", report.CutOff)
	}
	got := map[string]CutOffCall{}
	for _, call := range report.CutOff {
		got[call.EventID] = call
	}
	if call := got[cancelled]; call.Outcome != runtime.ToolCancelledType || call.OutcomeID != cancel.ID || call.Target != "make test" {
		t.Fatalf("cancelled = %+v", call)
	}
	if call := got[interrupted]; call.Outcome != runtime.ToolInterruptedType || call.RecordedBy != successor.PID {
		t.Fatalf("interrupted = %+v", call)
	}
	if call := got[open]; call.Outcome != "" || call.PID != worker.PID {
		t.Fatalf("open = %+v", call)
	}
	if _, ok := got[finished]; ok {
		t.Fatal("a finished call is not cut off")
	}
	if report.Processes[0].SupersededBy != successor.PID {
		t.Fatalf("processes = %+v", report.Processes)
	}
	var text bytes.Buffer
	report.WriteText(&text)
	for _, want := range []string{"superseded by " + successor.PID, "tool calls started and not finished (3)", `"rm -rf build"  no outcome`, "interrupted; " + successor.PID + " was told"} {
		if !strings.Contains(text.String(), want) {
			t.Fatalf("text lacks %q:\n%s", want, text.String())
		}
	}
}
