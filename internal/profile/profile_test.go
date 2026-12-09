package profile_test

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"aos/internal/profile"
	"aos/internal/profile/profiletest"
)

const eps = 1e-6

func near(t *testing.T, what string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 0.0015 {
		t.Errorf("%s = %.4f, want %.4f", what, got, want)
	}
}

// writeRound writes b as a round directory (state/ plus driver files) and
// returns the directory.
func writeRound(t *testing.T, b *profiletest.Builder, without ...string) string {
	t.Helper()
	dir := t.TempDir()
	if err := b.Write(filepath.Join(dir, "state"), without...); err != nil {
		t.Fatal(err)
	}
	return dir
}

func load(t *testing.T, dir string) *profile.Round {
	t.Helper()
	in, err := profile.RoundInputs(dir)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := profile.Load(in)
	if err != nil {
		t.Fatal(err)
	}
	r, err := profile.Build(rec)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// checkTimelines: every process's timeline runs gapless from its start to
// its end, and the critical path from the round's start to its end.
func checkTimelines(t *testing.T, r *profile.Round) {
	t.Helper()
	for _, pid := range r.Order {
		p := r.Processes[pid]
		cursor := p.Start
		for _, s := range r.Timeline(pid) {
			if !s.Start.Equal(cursor) || !s.End.After(s.Start) {
				t.Fatalf("%s timeline breaks at %v: segment %s %v-%v", pid, cursor, s.Class, s.Start, s.End)
			}
			cursor = s.End
		}
		if !cursor.Equal(p.End) {
			t.Fatalf("%s timeline ends at %v, process at %v", pid, cursor, p.End)
		}
	}
	cursor := r.Start
	for _, s := range r.CriticalPath() {
		if !s.Start.Equal(cursor) || !s.End.After(s.Start) {
			t.Fatalf("critical path breaks at %v: %s %s %v-%v", cursor, s.PID, s.Class, s.Start, s.End)
		}
		cursor = s.End
	}
	if !cursor.Equal(r.End) {
		t.Fatalf("critical path ends at %v, round at %v", cursor, r.End)
	}
}

func sum(m map[string]float64) float64 {
	total := 0.0
	for _, v := range m {
		total += v
	}
	return total
}

func TestTwoAgentRoundWithADelegation(t *testing.T) {
	dir := writeRound(t, profiletest.TwoAgent())
	if err := profiletest.Budget(filepath.Join(dir, "budget", "gpu.jsonl"), [2]float64{8, 16}); err != nil {
		t.Fatal(err)
	}
	if err := profiletest.CardWatch(filepath.Join(dir, "cardwatch.json"), 4, 2, 5, 0, 20); err != nil {
		t.Fatal(err)
	}
	r := load(t, dir)
	checkTimelines(t, r)
	if r.Source != "records" || r.Root != "pid-000001" {
		t.Fatalf("source %q root %q", r.Source, r.Root)
	}
	if got := strings.Join(r.Order, ","); got != "pid-000001,pid-000002,pid-000003" {
		t.Fatalf("order %s", got)
	}
	s := r.Summarize()
	near(t, "wall", s.Round.WallS, 20)
	cp := s.CriticalPath
	near(t, "path sum", sum(cp.Classes), 20)
	near(t, "path wall", cp.WallS, 20)
	near(t, "model on path", cp.Classes[profile.ModelCall], 8)
	near(t, "gpu on path", cp.Classes[profile.ToolGPU], 8)
	near(t, "tool.other on path", cp.Classes[profile.ToolOther], 0.2+1.3+0.7)
	if cp.Classes[profile.WaitChild] != 0 {
		t.Errorf("a wait on a delegate is on the path: %v", cp.Classes)
	}
	// The trainer's whole life is on the path, and the supervisor's own work.
	near(t, "trainer on path", cp.ByProcess["pid-000003"], 17.9-4.51)
	// Handoffs: the delegate's spawn (4.50-4.51) and its result (17.90-18.00).
	near(t, "handoffs", cp.Handoff, 0.11)
	near(t, "gate on path", cp.Classes["runtime.gate"], 0.3)
	// Up to a process record: the root's exit after the gate (0.5), the trainer's
	// spawn (0.01), and each agent's exit after its last call (0.1 + 0.1).
	near(t, "process records on path", cp.Classes["runtime.process"], 0.5+0.01+0.1+0.1)
	if cp.Classes[profile.Unaccounted] <= 0 {
		t.Errorf("no unaccounted time on the path: %v", cp.Classes)
	}
	// Off the path: the waits on delegates, and nothing of the trainer.
	near(t, "off-path waits", s.OffPath[profile.WaitChild], (19.2-0.01)+(18.0-4.5))
	near(t, "process time", sum(s.ProcessTime), 20+(19.2-0.01)+(17.9-4.51))
	for class, v := range s.OffPath {
		if class != profile.WaitChild && v > eps {
			t.Errorf("off path %s = %v; one process runs at a time here", class, v)
		}
	}
	// DAG edges: the root's wait on its entry agent, the supervisor's on the trainer.
	if len(s.Delegations) != 2 || !s.Delegations[0].Implicit || s.Delegations[1].Parent != "pid-000002" ||
		s.Delegations[1].Children[0] != "pid-000003" || s.Delegations[1].Agent != "trainer" {
		t.Fatalf("delegations %+v", s.Delegations)
	}
	near(t, "delegation start", s.Delegations[1].StartS, 4.5)
	near(t, "delegation end", s.Delegations[1].EndS, 18.0)

	// Card: busy 8-16 from the budget file, all of it under the trainrun call.
	near(t, "card busy", s.Card.BusyS, 8)
	near(t, "utilization", s.Card.Utilization, 0.4)
	near(t, "path while busy", s.Card.PathWhileBusy[profile.ToolGPU], 8)
	if s.Card.BusySource != "budget" || s.Card.CardWatch == nil {
		t.Fatalf("card %+v", s.Card)
	}
	near(t, "cardwatch utilization", s.Card.CardWatch.Utilization, 0.5)

	// Counterfactuals: Amdahl on the path.
	byGroup := map[string]profile.Counterfactual{}
	for _, c := range s.Counterfactuals {
		byGroup[c.Group] = c
	}
	model := byGroup["model"]
	near(t, "model share", model.Share, 0.4)
	near(t, "model 2x", model.Cases[0].RoundS, 16)
	near(t, "model removed", model.Cases[3].RoundS, 12)
	near(t, "gpu 4x", byGroup["gpu"].Cases[1].RoundS, 14)

	if s.Model.Calls != 5 || s.Model.PromptTokens != 5400 || s.Model.CompletionTokens != 440 {
		t.Fatalf("model %+v", s.Model)
	}
	if len(s.Missing) != 0 {
		t.Fatalf("missing %v", s.Missing)
	}
}

func TestSleepPollLoopWhileTheCardIsBusy(t *testing.T) {
	dir := writeRound(t, profiletest.SleepPoll())
	if err := profiletest.Budget(filepath.Join(dir, "budget", "gpu.jsonl"), [2]float64{125, 130}); err != nil {
		t.Fatal(err)
	}
	r := load(t, dir)
	checkTimelines(t, r)
	s := r.Summarize()
	cp := s.CriticalPath.Classes
	near(t, "wall", s.Round.WallS, 192)
	near(t, "polls while busy", cp[profile.WaitPollGPU], 60+60+1)
	near(t, "sleeps after", cp[profile.WaitSleep], 59)
	near(t, "launch", cp[profile.ToolOther], 1)
	near(t, "model", cp[profile.ModelCall], 2+2+2+2+1)
	if cp[profile.ToolGPU] != 0 {
		t.Errorf("a poll counted as a trainrun call: %v", cp)
	}
	near(t, "model while busy", s.Card.PathWhileBusy[profile.ModelCall], 4)
	near(t, "utilization", s.Card.Utilization, round3(125.0/192))
	for _, c := range s.Counterfactuals {
		if c.Group == "gpu" {
			near(t, "gpu on path", c.OnPathS, 121)
			near(t, "gpu 2x saves", c.Cases[0].SavedS, 60.5)
		}
		if c.Group == "waiting" {
			near(t, "waiting on path", c.OnPathS, 59)
		}
	}
}

func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

func TestMissingCardwatchAndBudget(t *testing.T) {
	t.Run("no card record: trainrun counted whole, unmeasured", func(t *testing.T) {
		r := load(t, writeRound(t, profiletest.TwoAgent()))
		checkTimelines(t, r)
		s := r.Summarize()
		joined := strings.Join(s.Missing, "; ")
		if !strings.Contains(joined, "cardwatch.json") || !strings.Contains(joined, "budget") {
			t.Fatalf("missing %v", s.Missing)
		}
		near(t, "unmeasured", s.CriticalPath.Classes[profile.ToolGPUUnmeasured], 10)
		if s.CriticalPath.Classes[profile.ToolGPU] != 0 || s.Card.BusySource != "" || s.Card.BusyS != 0 || s.Card.CardWatch != nil {
			t.Fatalf("card %+v classes %v", s.Card, s.CriticalPath.Classes)
		}
		var text bytes.Buffer
		if err := s.WriteText(&text); err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(text.String(), "no card record places GPU work in time") {
			t.Fatalf("text:\n%s", text.String())
		}
	})
	t.Run("exit.json only: placed at the end of its trainrun call", func(t *testing.T) {
		dir := writeRound(t, profiletest.TwoAgent())
		if err := profiletest.Exit(filepath.Join(dir, "workspace", "runs"), "ft1", "ok", 9); err != nil {
			t.Fatal(err)
		}
		r := load(t, dir)
		s := r.Summarize()
		if s.Card.BusySource != "exit" || s.Card.Runs != 1 || s.Card.Exits[0].Status != "ok" {
			t.Fatalf("card %+v", s.Card)
		}
		near(t, "gpu", s.CriticalPath.Classes[profile.ToolGPU], 9)
		near(t, "trainrun off the card", s.CriticalPath.Classes[profile.ToolOther], 0.2+1)
	})
}

func TestBackoffInFlightAndParkedTime(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "worker", 0)
	b.ModelError("pid-000002", 1, 2, 3*time.Second)
	b.Model("pid-000002", 5, 6, 10, 1)
	b.Transition("pid-000002", "blocked", 7)
	b.Transition("pid-000002", "running", 9)
	b.ModelStart("pid-000002", 10)
	b.Exit("pid-000002", 12, 1)
	b.Exit("pid-000001", 12.5, 1)
	r := load(t, writeRound(t, b))
	checkTimelines(t, r)
	s := r.Summarize()
	cp := s.CriticalPath.Classes
	near(t, "backoff", cp[profile.WaitBackoff], 3)
	near(t, "blocked", cp[profile.WaitBlocked], 2)
	near(t, "model incl. failed and in-flight calls", cp[profile.ModelCall], 1+1+2)
	if s.Model.InFlight != 1 || s.Model.Errors != 1 || s.Model.Calls != 3 {
		t.Fatalf("model %+v", s.Model)
	}
	if !strings.Contains(strings.Join(s.Notes, "\n"), "in flight") {
		t.Fatalf("notes %v", s.Notes)
	}
}

func TestGapsAreRuntimeUpToTheLastRecordThenUnaccounted(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "worker", 0)
	b.Model("pid-000002", 1, 2, 10, 1)
	b.Tool("pid-000002", "read_file path=a", 2, 3)
	b.Checkpoint("pid-000002", 3.5)
	b.Event("pid-000002", "memory.compacted", 4, nil)
	b.Model("pid-000002", 6, 7, 10, 1)
	b.Exit("pid-000002", 7, 0)
	b.Exit("pid-000001", 7, 0)
	r := load(t, writeRound(t, b))
	checkTimelines(t, r)
	var got []string
	for _, s := range r.Timeline("pid-000002") {
		got = append(got, s.Class)
	}
	// 0-1: spawn records at 0 only, so unaccounted; 3-3.5 checkpoint; 3.5-4 memory; 4-6 unaccounted.
	want := "unaccounted model.call tool.other runtime.checkpoint runtime.memory unaccounted model.call"
	if strings.Join(got, " ") != want {
		t.Fatalf("timeline %v\nwant %s", got, want)
	}
	s := r.Summarize()
	near(t, "unaccounted", s.CriticalPath.Classes[profile.Unaccounted], 1+2)
}

func TestArtifactOnlyRound(t *testing.T) {
	dir := writeRound(t, profiletest.TwoAgent(), "kernel", "trace", "calls")
	r := load(t, dir)
	checkTimelines(t, r)
	if r.Source != "artifacts" {
		t.Fatalf("source %s", r.Source)
	}
	s := r.Summarize()
	if !strings.Contains(strings.Join(s.Missing, ";"), "kernel event log") {
		t.Fatalf("missing %v", s.Missing)
	}
	if got := strings.Join(r.Order, ","); got != "pid-000001,pid-000002,pid-000003" {
		t.Fatalf("order %s", got)
	}
	trainer := r.Processes["pid-000003"]
	if trainer.Parent != "pid-000002" || trainer.AgentID != "trainer" {
		t.Fatalf("trainer %+v", trainer)
	}
	// The trainer's window opens at the supervisor's checkpoint before it (2.31).
	if len(s.Delegations) != 2 || s.Delegations[1].Parent != "pid-000002" {
		t.Fatalf("delegations %+v", s.Delegations)
	}
	near(t, "window opens", s.Delegations[1].StartS, 2.31)
	near(t, "window closes", s.Delegations[1].EndS, 18.0)
	cp := s.CriticalPath.Classes
	// With no kernel log the round ends at its last artifact: the supervisor's run record.
	near(t, "path sum", sum(cp), 19.2)
	// The trainer's step to its checkpoint holds the trainrun call; its last step is its exit.
	near(t, "trainrun step", cp["step.trainrun"], 16.72-2.31)
	if cp[profile.ModelCall] != 0 || cp[profile.ToolOther] != 0 {
		t.Fatalf("artifact-only round split a step: %v", cp)
	}
	if s.Processes[2].Steps != 2 {
		t.Fatalf("trainer steps %d", s.Processes[2].Steps)
	}
}

func TestTheProfilerNeverReadsHiddenOrScores(t *testing.T) {
	dir := writeRound(t, profiletest.TwoAgent())
	hidden := filepath.Join(dir, "hidden", "state")
	if err := profiletest.TwoAgent().Write(hidden); err != nil {
		t.Fatal(err)
	}
	for _, in := range []profile.Inputs{
		{StateDir: hidden},
		{StateDir: filepath.Join(dir, "state"), CardWatch: filepath.Join(dir, "scores", "cardwatch.json")},
		{StateDir: filepath.Join(dir, "state"), BudgetFiles: []string{filepath.Join(dir, "hidden", "gpu.jsonl")}},
		{StateDir: filepath.Join(dir, "state"), RunsDir: filepath.Join(dir, "scores")},
	} {
		if _, err := profile.Load(in); !errors.Is(err, profile.ErrForbidden) {
			t.Errorf("Load(%+v) = %v, want ErrForbidden", in, err)
		}
	}
	if _, err := profile.RoundInputs(filepath.Join(dir, "hidden")); !errors.Is(err, profile.ErrForbidden) {
		t.Errorf("RoundInputs(hidden) = %v", err)
	}
	// A run directory named scores is passed over, not read.
	runs := filepath.Join(dir, "workspace", "runs")
	if err := os.MkdirAll(filepath.Join(runs, "scores"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(runs, "scores", "exit.json"), []byte("not json"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := profiletest.Exit(runs, "ft1", "ok", 9); err != nil {
		t.Fatal(err)
	}
	r := load(t, dir)
	if len(r.Card.Exits) != 1 || r.Card.Exits[0].Run != "ft1" {
		t.Fatalf("exits %+v", r.Card.Exits)
	}
}

func TestTornLinesAndForeignPayloadsAreNoted(t *testing.T) {
	dir := writeRound(t, profiletest.TwoAgent())
	trace := filepath.Join(dir, "state", "run", "trace.jsonl")
	f, err := os.OpenFile(trace, os.O_APPEND|os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	f.WriteString(`{"seq": 999, "time": "2026-12-06T10:0`)
	f.Close()
	// A payload that no longer matches its hash is skipped, not trusted.
	id := trainerRunID(t)
	payload := filepath.Join(dir, "state", "artifacts", "payloads", id+".json")
	if err := os.WriteFile(payload, []byte(`{"agent_id":"x"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	r := load(t, dir)
	notes := strings.Join(r.Notes, "\n")
	if !strings.Contains(notes, "trace.jsonl: 1 line(s) did not decode") || !strings.Contains(notes, "payload "+id+" skipped: sha256 does not match") {
		t.Fatalf("notes %v", r.Notes)
	}
	s := r.Summarize()
	near(t, "path still whole", s.CriticalPath.WallS, 20)
}

func TestTraceExport(t *testing.T) {
	dir := writeRound(t, profiletest.TwoAgent())
	if err := profiletest.Budget(filepath.Join(dir, "budget", "gpu.jsonl"), [2]float64{8, 16}); err != nil {
		t.Fatal(err)
	}
	r := load(t, dir)
	var buf bytes.Buffer
	if err := r.WriteTrace(&buf, profile.TraceOptions{}); err != nil {
		t.Fatal(err)
	}
	var file struct {
		TraceEvents []profile.TraceEvent `json:"traceEvents"`
	}
	if err := json.Unmarshal(buf.Bytes(), &file); err != nil {
		t.Fatal(err)
	}
	threads := map[int]string{}
	pathUS := 0.0
	counters := 0
	byTID := map[int]float64{}
	for _, e := range file.TraceEvents {
		switch e.Ph {
		case "M":
			if e.Name == "thread_name" {
				threads[e.TID] = e.Args["name"].(string)
			}
		case "X":
			if e.Dur == nil || *e.Dur < 0 || e.TS < 0 {
				t.Fatalf("bad span %+v", e)
			}
			if e.TID == 0 {
				pathUS += *e.Dur
			} else {
				byTID[e.TID] += *e.Dur
			}
		case "C":
			counters++
		}
	}
	if threads[0] != "critical path" || threads[2] != "supervisor (pid-000002)" || threads[3] != "trainer (pid-000003)" {
		t.Fatalf("threads %v", threads)
	}
	near(t, "path track", pathUS/1e6, 20)
	near(t, "trainer track", byTID[3]/1e6, 17.9-4.51)
	if counters != 3 {
		t.Fatalf("counter events %d, want 3 (idle, busy, idle)", counters)
	}
	// The trace keeps no tool result, and by default no call's arguments:
	// only the tool's name.
	if strings.Contains(buf.String(), "read_file ok") {
		t.Fatal("a tool result reached the trace")
	}
	if strings.Contains(buf.String(), "README.md") || strings.Contains(buf.String(), "train.py") || !strings.Contains(buf.String(), `"name":"read_file"`) {
		t.Fatalf("arguments in the default trace, or no tool name:\n%s", buf.String())
	}
	buf.Reset()
	if err := r.WriteTrace(&buf, profile.TraceOptions{Args: true}); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), `"call":"read_file path=README.md"`) {
		t.Fatal("-args left the call's arguments out")
	}
}

// The trace keeps 117 characters of a command; a trainrun call whose
// trainrun.py comes later is still one, by its intent or its outcome.
func TestALongTrainrunCommandIsFoundPastTheTracesCut(t *testing.T) {
	long := "run command=W=/some/rather/long/workspace/path/for/this/round/that/goes/on; cd $W && env A=1 B=2 C=3 /opt/envs/flowkpt/bin/python -I -B /opt/code/bench/ch14-flowkpt/trusted/trainrun.py --run-dir runs/ft1 -- python train.py"
	for _, cut := range []string{"none", "artifacts"} {
		b := profiletest.New()
		b.Spawn("pid-000001", "", "", 0)
		b.Spawn("pid-000002", "pid-000001", "trainer", 0)
		b.Tool("pid-000002", long, 1, 5)
		b.Exit("pid-000002", 6, 0)
		b.Exit("pid-000001", 6, 0)
		if !strings.Contains(b.Trace[1].Detail, "...") || strings.Contains(b.Trace[1].Detail, "trainrun") {
			t.Fatalf("the trace was not cut as AOS cuts it: %s", b.Trace[1].Detail)
		}
		r := load(t, writeRound(t, b, cut))
		near(t, cut+": unmeasured trainrun", r.Summarize().CriticalPath.Classes[profile.ToolGPUUnmeasured], 4)
	}
}

// A symlink inside a round that leads into a scores or hidden directory is
// refused like the path itself; so is one that does not resolve.
func TestSymlinksIntoScoresOrHiddenAreRefused(t *testing.T) {
	setup := func(t *testing.T) (string, string) {
		dir := writeRound(t, profiletest.TwoAgent())
		scores := filepath.Join(dir, "scores")
		if err := os.MkdirAll(scores, 0o755); err != nil {
			t.Fatal(err)
		}
		return dir, scores
	}
	moveAndLink := func(t *testing.T, path, target string) {
		t.Helper()
		if err := os.Rename(path, target); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(target, path); err != nil {
			t.Fatal(err)
		}
	}
	refused := func(t *testing.T, in profile.Inputs) {
		t.Helper()
		if _, err := profile.Load(in); !errors.Is(err, profile.ErrForbidden) {
			t.Fatalf("Load = %v, want ErrForbidden", err)
		}
	}
	roundIn := func(t *testing.T, dir string) profile.Inputs {
		t.Helper()
		in, err := profile.RoundInputs(dir)
		if err != nil {
			t.Fatal(err)
		}
		return in
	}
	t.Run("a record file", func(t *testing.T) {
		dir, scores := setup(t)
		moveAndLink(t, filepath.Join(dir, "state", "run", "trace.jsonl"), filepath.Join(scores, "trace.jsonl"))
		refused(t, roundIn(t, dir))
	})
	t.Run("a record directory", func(t *testing.T) {
		dir, scores := setup(t)
		moveAndLink(t, filepath.Join(dir, "state", "kernel"), filepath.Join(scores, "kernel"))
		refused(t, roundIn(t, dir))
	})
	t.Run("an artifact payload", func(t *testing.T) {
		dir, scores := setup(t)
		id := trainerRunID(t)
		moveAndLink(t, filepath.Join(dir, "state", "artifacts", "payloads", id+".json"), filepath.Join(scores, id+".json"))
		refused(t, roundIn(t, dir))
	})
	t.Run("a budget file", func(t *testing.T) {
		dir, scores := setup(t)
		if err := profiletest.Budget(filepath.Join(scores, "gpu.jsonl"), [2]float64{8, 16}); err != nil {
			t.Fatal(err)
		}
		if err := os.MkdirAll(filepath.Join(dir, "budget"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(scores, "gpu.jsonl"), filepath.Join(dir, "budget", "gpu.jsonl")); err != nil {
			t.Fatal(err)
		}
		in := roundIn(t, dir)
		if len(in.BudgetFiles) != 1 {
			t.Fatalf("budget files %v", in.BudgetFiles)
		}
		refused(t, in)
	})
	t.Run("the state directory, by a hidden link", func(t *testing.T) {
		dir := t.TempDir()
		hidden := filepath.Join(dir, "hidden", "r")
		if err := profiletest.TwoAgent().Write(filepath.Join(hidden, "state")); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(hidden, filepath.Join(dir, "round")); err != nil {
			t.Fatal(err)
		}
		if _, err := profile.RoundInputs(filepath.Join(dir, "round")); !errors.Is(err, profile.ErrForbidden) {
			t.Fatalf("RoundInputs = %v", err)
		}
		refused(t, profile.Inputs{StateDir: filepath.Join(dir, "round", "state")})
	})
	t.Run("a link that does not resolve", func(t *testing.T) {
		dir, _ := setup(t)
		dangling := filepath.Join(dir, "cardwatch.json")
		if err := os.Symlink(filepath.Join(dir, "gone", "cardwatch.json"), dangling); err != nil {
			t.Fatal(err)
		}
		refused(t, profile.Inputs{StateDir: filepath.Join(dir, "state"), CardWatch: dangling})
		loop := filepath.Join(dir, "state", "run", "calls.jsonl")
		if err := os.Remove(loop); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(loop, loop); err != nil {
			t.Fatal(err)
		}
		refused(t, roundIn(t, dir))
	})
	t.Run("a run directory is passed over, with a note", func(t *testing.T) {
		dir, scores := setup(t)
		if err := profiletest.Exit(scores, "ft9", "ok", 5); err != nil {
			t.Fatal(err)
		}
		runs := filepath.Join(dir, "workspace", "runs")
		if err := profiletest.Exit(runs, "ft1", "ok", 9); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join(scores, "ft9"), filepath.Join(runs, "ft9")); err != nil {
			t.Fatal(err)
		}
		r := load(t, dir)
		if len(r.Card.Exits) != 1 || r.Card.Exits[0].Run != "ft1" || !strings.Contains(strings.Join(r.Notes, "\n"), "passed over (hidden or scores): ft9") {
			t.Fatalf("exits %+v notes %v", r.Card.Exits, r.Notes)
		}
	})
	t.Run("links that stay inside the round are fine", func(t *testing.T) {
		dir, _ := setup(t)
		other := filepath.Join(dir, "elsewhere")
		if err := os.MkdirAll(other, 0o755); err != nil {
			t.Fatal(err)
		}
		moveAndLink(t, filepath.Join(dir, "state", "run", "trace.jsonl"), filepath.Join(other, "trace.jsonl"))
		r := load(t, dir)
		near(t, "wall", r.Summarize().CriticalPath.WallS, 20)
	})
}

// trainerRunID is the trainer's agent_run in profiletest.TwoAgent: one of
// the payloads the profiler reads.
func trainerRunID(t *testing.T) string {
	t.Helper()
	for _, a := range profiletest.TwoAgent().Artifacts {
		if a.Type == "agent_run" && a.ProducerPID == "pid-000003" {
			return a.ID
		}
	}
	t.Fatal("no agent_run for pid-000003")
	return ""
}

// blockingSpawn is ch14-b2 round 01's shape: a supervisor starts an auditor
// with spawn_agent, which blocks until the auditor exits.
//
//	pid-000002  model 0.1-1.1; spawn_agent 1.2-101.2; model 101.3-102.3; exit 102.4
//	pid-000003  spawned at 1.21; model 1.3-100.3; exit 101.1 (code 1)
func blockingSpawn(handler, namePID bool, spawnAt float64) *profiletest.Builder {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.RunSpec("pid-000001", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0)
	b.Model("pid-000002", 0.1, 1.1, 100, 10)
	b.Checkpoint("pid-000002", 1.15)
	b.Spawn("pid-000003", "pid-000002", "auditor", spawnAt)
	b.Model("pid-000003", 1.3, 100.3, 100, 10)
	b.Checkpoint("pid-000003", 50)
	b.Exit("pid-000003", 101.1, 1)
	b.AgentRun("pid-000003", "pid-000002", 101.1)
	b.SpawnAgent("pid-000002", "pid-000003", "auditor", 1.2, 101.2, 0, handler, namePID)
	b.Checkpoint("pid-000002", 101.25)
	b.Model("pid-000002", 101.3, 102.3, 100, 10)
	b.Exit("pid-000002", 102.4, 0)
	b.AgentRun("pid-000002", "pid-000001", 102.4)
	b.Exit("pid-000001", 103, 0)
	return b
}

func TestABlockingSpawnAgentIsAChildEdge(t *testing.T) {
	for _, c := range []struct {
		name             string
		handler, namePID bool
		spawnAt          float64
		pairing          string
	}{
		{"the handler's delegate_result", true, true, 1.21, profile.PairDelegateResult},
		{"the call's result", false, true, 1.21, profile.PairSpawnResult},
		{"the child's spawn record", false, false, 1.21, profile.PairSpawnRecord},
	} {
		t.Run(c.name, func(t *testing.T) {
			r := load(t, writeRound(t, blockingSpawn(c.handler, c.namePID, c.spawnAt)))
			s := r.Summarize()
			checkTimelines(t, r)
			if strings.Contains(strings.Join(s.Notes, "\n"), "overlapping activity trimmed") {
				t.Fatalf("notes %v", s.Notes)
			}
			if len(s.Delegations) != 2 {
				t.Fatalf("delegations %+v", s.Delegations)
			}
			d := s.Delegations[1]
			if d.Parent != "pid-000002" || d.Children[0] != "pid-000003" || d.Via != "spawn_agent" || d.Pairing != c.pairing || d.Async || d.Agent != "auditor" {
				t.Fatalf("delegation %+v", d)
			}
			near(t, "window", d.EndS-d.StartS, 100)
			cp := s.CriticalPath
			near(t, "auditor on path", cp.ByProcess["pid-000003"], 101.1-1.21)
			near(t, "model on path", cp.Classes[profile.ModelCall], 1+99+1)
			if cp.Classes[profile.ToolOther] != 0 {
				t.Fatalf("the spawn call stayed a tool on the path: %v", cp.Classes)
			}
			near(t, "supervisor waits", s.Processes[1].Classes[profile.WaitChild], 100)
		})
	}
}

// asyncSpawn: spawn_agent returns at 2 while the auditor runs to 41. The
// supervisor works, then polls; with join, its second poll (36-66) holds the
// auditor's exit; without, the auditor exits during a model call (40-45).
func asyncSpawn(join bool) *profiletest.Builder {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0)
	b.Model("pid-000002", 0, 1, 100, 10)
	b.Spawn("pid-000003", "pid-000002", "auditor", 1.01)
	b.Model("pid-000003", 1.1, 40, 100, 10)
	b.Exit("pid-000003", 41, 0)
	b.SpawnAgent("pid-000002", "pid-000003", "auditor", 1, 2, 1.999, true, true)
	b.Model("pid-000002", 2, 5, 100, 10)
	poll := "run command=sleep 30; cat audit/STATUS"
	b.Tool("pid-000002", poll, 5, 35)
	if join {
		b.Model("pid-000002", 35, 36, 100, 10)
		b.Tool("pid-000002", poll, 36, 66)
	} else {
		b.Model("pid-000002", 35, 45, 100, 10)
		b.Tool("pid-000002", poll, 45, 66)
	}
	b.Model("pid-000002", 66, 67, 100, 10)
	b.Exit("pid-000002", 68, 0)
	b.Exit("pid-000001", 69, 0)
	return b
}

func TestAnAsyncSpawnAgentJoinsAtTheParentsWait(t *testing.T) {
	t.Run("joined: the path follows the child to its exit", func(t *testing.T) {
		r := load(t, writeRound(t, asyncSpawn(true)))
		checkTimelines(t, r)
		s := r.Summarize()
		d := s.Delegations[1]
		if !d.Async || d.Via != "spawn_agent" || d.Pairing != profile.PairDelegateResult || d.JoinedS == nil {
			t.Fatalf("delegation %+v", d)
		}
		near(t, "joined at", *d.JoinedS, 41)
		cp := s.CriticalPath
		near(t, "auditor on path", cp.ByProcess["pid-000003"], 41-1.01)
		// The supervisor's own work: 0-1, the poll's rest 41-66, 66-67 and its exit.
		near(t, "supervisor on path", cp.ByProcess["pid-000002"], 1+25+1+1)
		near(t, "sleep on path", cp.Classes[profile.WaitSleep], 25)
		// Its work beside the auditor is off the path, its spawn call included.
		near(t, "supervisor model off path", s.OffPath[profile.ModelCall], 3+1)
		near(t, "supervisor sleeps off path", s.OffPath[profile.WaitSleep], 30+5)
		near(t, "spawn call off path", s.OffPath[profile.ToolOther], 1)
		// The supervisor's timeline keeps its own work: the call is a tool, not a wait.
		near(t, "supervisor waits", s.Processes[1].Classes[profile.WaitChild], 0)
		if !strings.Contains(strings.Join(s.Notes, "\n"), "so the path follows it") {
			t.Fatalf("notes %v", s.Notes)
		}
	})
	t.Run("not joined: the child runs off the path", func(t *testing.T) {
		r := load(t, writeRound(t, asyncSpawn(false)))
		checkTimelines(t, r)
		s := r.Summarize()
		if d := s.Delegations[1]; !d.Async || d.JoinedS != nil {
			t.Fatalf("delegation %+v", d)
		}
		near(t, "auditor on path", s.CriticalPath.ByProcess["pid-000003"], 0)
		near(t, "spawn call on path", s.CriticalPath.Classes[profile.ToolOther], 1)
		near(t, "auditor off path", s.OffPath[profile.ModelCall], 40-1.1)
		if !strings.Contains(strings.Join(s.Notes, "\n"), "so it runs off the path") {
			t.Fatalf("notes %v", s.Notes)
		}
	})
}

// Two async children and one await_agents for both: the await is a wait,
// not tool time, and the path follows the child that ended it, the later.
func TestAwaitAgentsIsTheWaitAnAsyncChildEnds(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0)
	b.Model("pid-000002", 0, 1, 100, 10)
	b.Spawn("pid-000003", "pid-000002", "worker", 1.01)
	b.Model("pid-000003", 1.1, 20, 100, 10)
	b.Exit("pid-000003", 21, 0)
	b.SpawnAgent("pid-000002", "pid-000003", "worker", 1, 1.5, 1.499, true, true)
	b.Spawn("pid-000004", "pid-000002", "worker", 1.51)
	b.Model("pid-000004", 1.6, 30, 100, 10)
	b.Exit("pid-000004", 31, 0)
	b.SpawnAgent("pid-000002", "pid-000004", "worker", 1.5, 2, 1.999, true, true)
	b.Tool("pid-000002", "await_agents pids=pid-000003,pid-000004", 2, 31.5)
	b.Model("pid-000002", 31.5, 32.5, 100, 10)
	b.Tool("pid-000002", "integrate patches=art-000009", 32.5, 32.7)
	b.Tool("pid-000002", "verify", 32.7, 32.9)
	b.Exit("pid-000002", 33, 0)
	b.Exit("pid-000001", 34, 0)
	r := load(t, writeRound(t, b))
	checkTimelines(t, r)
	s := r.Summarize()
	near(t, "supervisor awaits", s.Processes[1].Classes[profile.WaitAwait], 29.5)
	near(t, "supervisor tool time", s.Processes[1].Classes[profile.ToolOther], 1)
	near(t, "integrate", s.Processes[1].Classes[profile.RuntimeIntegrate], 0.2)
	near(t, "verify", s.Processes[1].Classes[profile.ToolVerify], 0.2)
	for _, d := range s.Delegations[1:] {
		if !d.Async || d.JoinedS == nil {
			t.Fatalf("delegation %+v", d)
		}
	}
	near(t, "the later worker on path", s.CriticalPath.ByProcess["pid-000004"], 31-1.51)
	near(t, "the earlier worker off path", s.CriticalPath.ByProcess["pid-000003"], 0)
}

// With no record naming the child and its spawn recorded only after the call
// returned, the child is paired by agent name and order, and is async.
func TestASpawnAgentPairedByAgentNameAndOrder(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0)
	b.SpawnAgent("pid-000002", "pid-000003", "auditor", 1, 2, 0, false, false)
	b.Spawn("pid-000003", "pid-000002", "auditor", 2.5)
	b.Model("pid-000003", 3, 20, 100, 10)
	b.Exit("pid-000003", 21, 0)
	b.Tool("pid-000002", "run command=sleep 30", 2, 32)
	b.Exit("pid-000002", 33, 0)
	b.Exit("pid-000001", 34, 0)
	r := load(t, writeRound(t, b))
	checkTimelines(t, r)
	s := r.Summarize()
	d := s.Delegations[1]
	if d.Pairing != profile.PairAgentOrder || !d.Async || d.JoinedS == nil || d.Children[0] != "pid-000003" {
		t.Fatalf("delegation %+v", d)
	}
	near(t, "auditor on path", s.CriticalPath.ByProcess["pid-000003"], 21-2.5)
}

func TestASpawnAgentInAnArtifactOnlyRound(t *testing.T) {
	r := load(t, writeRound(t, blockingSpawn(true, true, 1.21), "kernel", "trace", "calls"))
	checkTimelines(t, r)
	s := r.Summarize()
	if len(s.Delegations) != 2 || s.Delegations[1].Via != "spawn_agent" || s.Delegations[1].Pairing != profile.PairSpawnResult || s.Delegations[1].Async {
		t.Fatalf("delegations %+v", s.Delegations)
	}
	// The window opens at the supervisor's checkpoint before the auditor's first record.
	near(t, "window opens", s.Delegations[1].StartS, 1.15)
	near(t, "auditor on path", s.CriticalPath.ByProcess["pid-000003"], 101.1-1.15)
}

// Calls beyond a step's first are counted by the reason the ledger gives
// (Ch 16 smoke-2: a supervisor made 31 calls in 30 steps). An older
// ledger's repair mark reads as repair; a second call with neither is
// unrecorded. The trace names each extra call's reason.
func TestExtraCallsAreCountedByReason(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0.01)
	at := 0.1
	call := func(step int, reason string, repair bool) {
		b.Model("pid-000002", at, at+0.5, 1000, 10)
		b.CallStep(step, reason, repair)
		at += 1
	}
	call(1, "", false)
	call(2, "", false)
	call(2, "retry", false)
	call(2, "retry", false)
	call(3, "", false)
	call(3, "repair", true)
	call(4, "", false)
	call(4, "", true) // an older ledger: repair marked, no reason
	call(5, "", false)
	call(5, "resend", false)
	call(6, "", false)
	call(6, "", false) // a second call the ledger says nothing about
	b.Exit("pid-000002", at, 0)
	b.Exit("pid-000001", at+0.1, 0)
	r := load(t, writeRound(t, b))
	s := r.Summarize()
	var sup profile.ProcessSummary
	for _, p := range s.Processes {
		if p.PID == "pid-000002" {
			sup = p
		}
	}
	want := map[string]int{"retry": 2, "repair": 2, "resend": 1, "unrecorded": 1}
	if sup.ModelCalls != 12 || !reflect.DeepEqual(sup.ExtraCalls, want) {
		t.Fatalf("calls %d, extra %v, want %v", sup.ModelCalls, sup.ExtraCalls, want)
	}
	reasons := map[string]int{}
	for _, a := range r.Processes["pid-000002"].Activities {
		if reason, ok := a.Args["reason"].(string); ok && a.Class == profile.ModelCall {
			reasons[reason]++
		}
	}
	if !reflect.DeepEqual(reasons, map[string]int{"retry": 2, "repair": 2, "resend": 1}) {
		t.Fatalf("activity reasons %v", reasons)
	}
}

// childlessFirstSpawn is ch16 counted trial 01's shape: the supervisor's
// first spawn_agent starts no child, and each of its next two starts a
// worker inside the call; neither result names the pid, there is no
// handler window, and each worker is joined by a sleep. With refused, the
// first call's outcome is a tool_error.
//
//	pid-000002  model 0-10; spawn_agent 10-10.003 (no child); model 10.02-20;
//	            spawn_agent 20-20.02; sleep 20.04-50; model 50.02-60;
//	            spawn_agent 60.02-60.08; sleep 60.1-100; model 100-101; exit 102
//	pid-000003  spawned 20.008; model 20.1-40; exit 41
//	pid-000004  spawned 60.05; model 60.1-90; exit 91
func childlessFirstSpawn(refused bool) *profiletest.Builder {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0)
	b.Model("pid-000002", 0, 10, 100, 10)
	if refused {
		b.SpawnRefused("pid-000002", "worker", 10, 10.003)
	} else {
		b.Tool("pid-000002", "spawn_agent agent_id=worker goal=work", 10, 10.003)
	}
	b.Checkpoint("pid-000002", 10.01)
	b.Model("pid-000002", 10.02, 20, 100, 10)
	b.Spawn("pid-000003", "pid-000002", "worker", 20.008)
	b.SpawnAgent("pid-000002", "pid-000003", "worker", 20, 20.02, 0, false, false)
	b.Model("pid-000003", 20.1, 40, 100, 10)
	b.Exit("pid-000003", 41, 0)
	b.Checkpoint("pid-000002", 20.03)
	b.Tool("pid-000002", "run command=sleep 30", 20.04, 50)
	b.Checkpoint("pid-000002", 50.01)
	b.Model("pid-000002", 50.02, 60, 100, 10)
	b.Checkpoint("pid-000002", 60.01)
	b.Spawn("pid-000004", "pid-000002", "worker", 60.05)
	b.SpawnAgent("pid-000002", "pid-000004", "worker", 60.02, 60.08, 0, false, false)
	b.Model("pid-000004", 60.1, 90, 100, 10)
	b.Exit("pid-000004", 91, 0)
	b.Tool("pid-000002", "run command=sleep 40", 60.1, 100)
	b.Model("pid-000002", 100, 101, 100, 10)
	b.Exit("pid-000002", 102, 0)
	b.Exit("pid-000001", 103, 0)
	return b
}

// A spawn_agent call that starts no child does not take a later call's
// child by order: each worker goes to the call that spawned it, the
// childless call stays a tool call, and no handoff stands in for a child
// that did not exist yet. Before the fix, pid-000003 went to the first
// call and pid-000004 to the second, and 40 s of handoff before
// pid-000004's start was classed runtime.checkpoint.
func TestAChildlessSpawnTakesNoLaterChild(t *testing.T) {
	for _, refused := range []bool{false, true} {
		r := load(t, writeRound(t, childlessFirstSpawn(refused)))
		checkTimelines(t, r)
		s := r.Summarize()
		var spawned []profile.DelegationOut
		for _, d := range s.Delegations {
			if d.Via == "spawn_agent" {
				spawned = append(spawned, d)
			}
		}
		if len(spawned) != 2 {
			t.Fatalf("refused=%t: delegations %+v", refused, s.Delegations)
		}
		for i, want := range []struct {
			child string
			start float64
		}{{"pid-000003", 20}, {"pid-000004", 60.02}} {
			d := spawned[i]
			if d.Children[0] != want.child || d.Pairing != profile.PairSpawnRecord || !d.Async || d.JoinedS == nil {
				t.Fatalf("refused=%t: delegation %d = %+v", refused, i, d)
			}
			near(t, "call start", d.StartS, want.start)
		}
		notes := strings.Join(s.Notes, "\n")
		wantNote := "names no child the records show"
		if refused {
			wantNote = "failed; it started no child"
		}
		if !strings.Contains(notes, "spawn_agent call at 2026-") || !strings.Contains(notes, wantNote) {
			t.Fatalf("refused=%t: notes %v", refused, s.Notes)
		}
		cp := s.CriticalPath
		if cp.Handoff > 0.1 {
			t.Fatalf("refused=%t: handoff %.3f s, classes %v", refused, cp.Handoff, cp.Classes)
		}
		if cp.Classes[profile.RuntimePrefix+"checkpoint"] > 0.1 {
			t.Fatalf("refused=%t: checkpoint on the path %.3f s", refused, cp.Classes[profile.RuntimePrefix+"checkpoint"])
		}
		near(t, "pid-000003 on the path", cp.ByProcess["pid-000003"], 41-20.008)
		near(t, "pid-000004 on the path", cp.ByProcess["pid-000004"], 91-60.05)
		near(t, "path sum", sum(cp.Classes), 103)
	}
}
