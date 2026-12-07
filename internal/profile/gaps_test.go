package profile_test

import (
	"strings"
	"testing"
	"time"

	"aos/internal/profile"
	"aos/internal/profile/profiletest"
)

// classSeconds sums pid's timeline by class.
func classSeconds(r *profile.Round, pid string) map[string]float64 {
	out := map[string]float64{}
	for _, s := range r.Timeline(pid) {
		out[s.Class] += s.Seconds()
	}
	return out
}

// A run whose outcome records its timing is split: the command keeps the
// tool's class, AOS's time around it is runtime.tool. The outcome is
// found by the intent its trace names, by time without one, and on a
// tool_error as on a tool_result. A run with no timing stays whole.
func TestARunsTimingSplitsItsCall(t *testing.T) {
	for _, c := range []struct {
		name               string
		failed, nameIntent bool
	}{{"named", false, true}, {"by time", false, false}, {"error", true, true}} {
		b := profiletest.New()
		b.Spawn("pid-000001", "", "lead", 0)
		b.TimedRun("pid-000001", "python make_data.py", 1, 11, 0.5, 8, 0.3, c.failed, c.nameIntent)
		b.Tool("pid-000001", "run command=ls", 11.5, 12)
		b.Exit("pid-000001", 13, 0)
		r := load(t, writeRound(t, b))
		checkTimelines(t, r)
		got := classSeconds(r, "pid-000001")
		// The command runs from 1.002+0.5 to 9.502; the call, 1 to 11.
		near(t, c.name+": runtime.tool", got[profile.RuntimeTool], 0.502+1.498)
		near(t, c.name+": tool.other", got[profile.ToolOther], 8+0.5)
		var run *profile.Segment
		for _, s := range r.Timeline("pid-000001") {
			if s.Name == "run" && s.Class == profile.ToolOther && s.Args["exec_ms"] != nil {
				run = &s
			}
		}
		if run == nil || run.Args["setup_ms"] != int64(500) || run.Args["finish_ms"] != int64(300) {
			t.Fatalf("%s: the command's span %+v", c.name, run)
		}
		want := profiletest.At(1.502)
		if !run.Start.Equal(want) || !run.End.Equal(want.Add(8*time.Second)) {
			t.Errorf("%s: command %v-%v", c.name, run.Start, run.End)
		}
		s := r.Summarize()
		if s.CriticalPath.Groups["runtime"] < 1.99 {
			t.Errorf("%s: runtime on the path %v", c.name, s.CriticalPath.Groups)
		}
	}
}

// Streamed calls' recorded first token splits their time, measured; calls
// without one are left out of it, and the split says so.
func TestStreamedCallsSplitAtTheFirstToken(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "lead", 0)
	b.ModelTokens("pid-000001", 1, 4, 1000, 0, 100)
	b.FirstToken(1000)
	b.ModelTokens("pid-000001", 6, 2, 1000, 0, 50)
	b.FirstToken(500)
	b.ModelTokens("pid-000001", 9, 3, 1000, 0, 80)
	b.Exit("pid-000001", 13, 0)
	r := load(t, writeRound(t, b))
	split := r.Summarize().ModelTokens
	f := split.Round.FirstToken
	if f == nil || f.N != 2 {
		t.Fatalf("first-token split %+v", f)
	}
	near(t, "total", f.TotalS, 6)
	near(t, "before", f.BeforeS, 1.5)
	near(t, "after", f.AfterS, 4.5)
	near(t, "share", f.Share, 0.25)
	near(t, "median", f.MedianS, 0.75)
	if !strings.Contains(split.Estimate, "first-token split") || !strings.Contains(split.Estimate, "measured") {
		t.Errorf("estimate %q", split.Estimate)
	}
	var out strings.Builder
	r.Summarize().WriteText(&out)
	if !strings.Contains(out.String(), "measured first token (queue+prefill before it, decode after): round 25% of 6.00s before it (n=2") {
		t.Errorf("text:\n%s", out.String())
	}
	var spans int
	for _, e := range r.Trace(profile.TraceOptions{}) {
		if e.Cat == profile.ModelCall && e.Args["first_token_ms"] != nil {
			spans++
			if e.Args["server_timing"] == nil {
				t.Errorf("no server timing on %+v", e)
			}
		}
	}
	if spans != 2 {
		t.Errorf("%d trace spans carry a first token", spans)
	}
}

// A delegate_result naming the event that started the child's run makes
// that process a child even when no other record ties it to this
// delegation: a parked child resumed, then replaced by a restart.
func TestADelegateResultNamesTheChildsStart(t *testing.T) {
	for _, named := range []bool{true, false} {
		b := profiletest.New()
		b.Spawn("pid-000001", "", "lead", 0)
		b.Delegate("pid-000001", "worker", 1)
		b.Spawn("pid-000002", "pid-000001", "worker", 1.1)
		b.Transition("pid-000002", "blocked", 3)
		b.DelegateResult("pid-000001", "pid-000002", 3.1)
		b.Delegate("pid-000001", "worker", 5)
		b.Transition("pid-000002", "running", 5.1)
		resumed := b.Events[len(b.Events)-1].ID
		b.Exit("pid-000002", 6, 1)
		b.Spawn("pid-000003", "pid-000001", "worker", 6.1)
		b.Exit("pid-000003", 8.5, 0)
		if named {
			b.DelegateResultStarted("pid-000001", "pid-000003", resumed, 9)
		} else {
			b.DelegateResult("pid-000001", "pid-000003", 9)
		}
		b.Exit("pid-000001", 10, 0)
		r := load(t, writeRound(t, b))
		checkTimelines(t, r)
		var second *profile.DelegationOut
		for _, d := range r.Summarize().Delegations {
			if d.StartS > 4 {
				second = &d
			}
		}
		if second == nil {
			t.Fatal("no second delegation")
		}
		got := strings.Join(second.Children, ",")
		if named && (second.StartEvent != resumed || got != "pid-000002,pid-000003") {
			t.Errorf("named: start event %q children %s", second.StartEvent, got)
		}
		if !named && (second.StartEvent != "" || got != "pid-000003") {
			t.Errorf("not named: start event %q children %s", second.StartEvent, got)
		}
	}
}
