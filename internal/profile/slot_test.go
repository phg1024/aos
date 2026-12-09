package profile_test

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"aos/internal/profile"
	"aos/internal/profile/profiletest"
)

// slotRound is a supervisor whose one delegation runs two workers at once
// against a backend with one slot:
//
//	pid-000002 supervisor  model 0.1-0.9; delegate 1.0 → result 14.1; model 14.2-15.0; exit 15.1
//	pid-000003 worker      model A 1.1-5.1; tool 5.1-6.0; waits 6.0-9.1 behind B; model C 9.1-9.9; exit 10.0
//	pid-000004 worker      waits 1.1-5.1 behind A; model B 5.1-9.1; tool 9.1-13.0; model D 13.0-13.9; exit 14.0
func slotRound() *profiletest.Builder {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0.01)
	b.Model("pid-000002", 0.1, 0.9, 1000, 50)
	b.Queued(0, 0)
	b.Delegate("pid-000002", "worker", 1.0)
	b.Spawn("pid-000003", "pid-000002", "worker", 1.01)
	b.Spawn("pid-000004", "pid-000002", "worker", 1.02)
	b.Model("pid-000003", 1.1, 5.1, 2000, 100) // A: seq 3
	b.Queued(0, 0)
	b.Model("pid-000004", 5.1, 9.1, 2000, 100) // B: seq 5
	b.Queued(4000, 3)
	b.ServerTimings(1000, 2900)
	b.Tool("pid-000003", "read_file path=a.go", 5.1, 6.0)
	b.Model("pid-000003", 9.1, 9.9, 2500, 40) // C
	b.Queued(3100, 5)
	b.Exit("pid-000003", 10.0, 0)
	b.Tool("pid-000004", "read_file path=b.go", 9.1, 13.0)
	b.Model("pid-000004", 13.0, 13.9, 2500, 40) // D
	b.Queued(0, 0)
	b.Exit("pid-000004", 14.0, 0)
	b.DelegateResult("pid-000002", "pid-000004", 14.1)
	b.Model("pid-000002", 14.2, 15.0, 3000, 60)
	b.Queued(0, 0)
	b.Exit("pid-000002", 15.1, 0)
	b.Exit("pid-000001", 15.5, 0)
	return b
}

// A slot wait is its own class on the waiting process; on the critical
// path it is the call that held the slot; a wait on workers that ran at
// once follows the one that ended last; and the summary reports the slot.
func TestASlotWaitIsAttributedToTheCallThatHeldTheSlot(t *testing.T) {
	r := load(t, writeRound(t, slotRound()))
	checkTimelines(t, r)
	s := r.Summarize()

	byPID := map[string]profile.ProcessSummary{}
	for _, p := range s.Processes {
		byPID[p.PID] = p
	}
	near(t, "worker 4 slot wait", byPID["pid-000004"].Classes[profile.WaitModelSlot], 4.0)
	near(t, "worker 3 slot wait", byPID["pid-000003"].Classes[profile.WaitModelSlot], 3.1)
	near(t, "worker 4 model", byPID["pid-000004"].Classes[profile.ModelCall], 4.9)

	cp := s.CriticalPath
	near(t, "path wall", cp.WallS, 15.5)
	near(t, "path sum", sum(cp.Classes), 15.5)
	// Worker 4 ended last, so the path is its life; its wait behind A is A.
	if cp.Classes[profile.WaitModelSlot] > eps {
		t.Errorf("a slot wait the holder covers is on the path: %v", cp.Classes)
	}
	near(t, "model on path", cp.Classes[profile.ModelCall], 0.8+4+4+0.9+0.8)
	near(t, "worker 3 on path (call A)", cp.ByProcess["pid-000003"], 4.0)
	near(t, "worker 4's tool on path", cp.Classes[profile.ToolOther], 3.9)
	near(t, "worker 3's wait off path", s.OffPath[profile.WaitModelSlot], 4.0+3.1)

	m := s.ModelSlot
	if m == nil {
		t.Fatal("no slot summary")
	}
	if m.Calls != 6 || m.Queued != 2 || m.TimedCalls != 1 {
		t.Fatalf("slot %+v", m)
	}
	near(t, "slot wait", m.WaitS, 7.1)
	near(t, "slot max wait", m.MaxWaitS, 4.0)
	near(t, "slot busy", m.BusyS, 0.8+4+4+0.8+0.9+0.8)
	near(t, "slot utilization", m.Utilization, (0.8+4+4+0.8+0.9+0.8)/15.5)
	near(t, "server compute", m.ServerComputeS, 3.9)
	near(t, "residual", m.ResidualS, 0.1)

	var text bytes.Buffer
	if err := s.WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "model slot: busy") || !strings.Contains(text.String(), "2 of 6 calls waited") {
		t.Errorf("text:\n%s", text.String())
	}
	var group bool
	for _, c := range s.Counterfactuals {
		group = group || c.Group == "model_slot"
	}
	if group {
		t.Errorf("a slot wait the holder covers has a counterfactual")
	}
}

// Where the holder's call does not cover the whole wait, the rest of it
// stays a slot wait on the path: the holder's other work, before and
// after its call, does not stand in for it.
//
//	pid-000002  tool 0.1-1.0; waits 1.0-5.0 behind H; model 5.0-6.0; exit 6.1
//	pid-000003  tool 0.1-2.0; model H 2.0-3.0; tool 3.0-5.4; exit 5.5
func TestASlotWaitTheHolderDoesNotCoverStaysOnThePath(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "a", 0.01)
	b.Spawn("pid-000003", "pid-000001", "b", 0.02)
	b.Tool("pid-000002", "read_file path=x", 0.1, 1.0)
	b.Tool("pid-000003", "read_file path=y", 0.1, 2.0)
	b.Model("pid-000003", 2.0, 3.0, 10, 1) // H: seq 1
	b.Queued(0, 0)
	b.Tool("pid-000003", "read_file path=z", 3.0, 5.4)
	b.Exit("pid-000003", 5.5, 0)
	b.Model("pid-000002", 5.0, 6.0, 10, 1)
	b.Queued(4000, 1)
	b.Exit("pid-000002", 6.1, 0)
	b.Exit("pid-000001", 6.2, 0)
	r := load(t, writeRound(t, b))
	checkTimelines(t, r)
	s := r.Summarize()
	cp := s.CriticalPath
	near(t, "path sum", sum(cp.Classes), 6.2)
	near(t, "uncovered slot wait", cp.Classes[profile.WaitModelSlot], 3.0)
	near(t, "the holder's call on the path", cp.ByProcess["pid-000003"], 1.0)
}

// A ledger without the limiter's fields gives no slot summary and no slot
// class: profiles of earlier rounds are unchanged.
func TestNoSlotSummaryWithoutTheLimiter(t *testing.T) {
	r := load(t, writeRound(t, profiletest.TwoAgent()))
	s := r.Summarize()
	if s.ModelSlot != nil {
		t.Fatalf("slot %+v", s.ModelSlot)
	}
	data, err := json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(data, []byte("model_slot")) || bytes.Contains(data, []byte("queued")) || bytes.Contains(data, []byte("via_slot")) {
		t.Errorf("summary mentions the slot: %s", data)
	}
	var text bytes.Buffer
	if err := s.WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(text.String(), "slot") {
		t.Errorf("text mentions the slot:\n%s", text.String())
	}
	for _, e := range r.Trace(profile.TraceOptions{}) {
		if _, ok := e.Args["via"]; ok {
			t.Errorf("trace span marked via: %+v", e)
		}
	}
}

// viaSlot is the trace's critical-path spans marked reached through a slot.
func viaSlot(t *testing.T, r *profile.Round) []profile.TraceEvent {
	t.Helper()
	var out []profile.TraceEvent
	for _, e := range r.Trace(profile.TraceOptions{}) {
		if e.Cat == "critical_path" && e.Args["via"] == "slot" {
			out = append(out, e)
		}
	}
	return out
}

// The path's time reached through a slot wait is reported apart: B's wait
// behind A's call is A's call on the path, which via_slot_s counts and the
// trace marks with its holder and waiter. The classes are unchanged.
//
//	pid-000003  model A 0.1-4.1; exit 4.2
//	pid-000002  waits 0.1-4.1 behind A; model B 4.1-5.0; exit 5.1
func TestTheTimeReachedThroughASlotIsReported(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "b", 0.01)
	b.Spawn("pid-000003", "pid-000001", "a", 0.02)
	b.Model("pid-000003", 0.1, 4.1, 10, 1) // A: seq 1
	b.Queued(0, 0)
	b.Model("pid-000002", 4.1, 5.0, 10, 1) // B
	b.Queued(4000, 1)
	b.Exit("pid-000003", 4.2, 0)
	b.Exit("pid-000002", 5.1, 0)
	b.Exit("pid-000001", 5.2, 0)
	r := load(t, writeRound(t, b))
	checkTimelines(t, r)
	s := r.Summarize()
	cp := s.CriticalPath
	near(t, "path sum", sum(cp.Classes), 5.2)
	near(t, "A on the path", cp.ByProcess["pid-000003"], 4.0)
	near(t, "via slot", cp.ViaSlotS, 4.0)
	near(t, "model on the path", cp.Classes[profile.ModelCall], 4.0+0.9)
	spans := viaSlot(t, r)
	if len(spans) != 1 || spans[0].Args["slot_holder"] != "pid-000003" || spans[0].Args["slot_waiter"] != "pid-000002" || spans[0].Args["process"] != "pid-000003" {
		t.Fatalf("via-slot spans: %+v", spans)
	}
	near(t, "via-slot span start", spans[0].TS/1e6, 0.1)
	near(t, "via-slot span length", *spans[0].Dur/1e6, 4.0)
	var text bytes.Buffer
	if err := s.WriteText(&text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "reached through slot waits") {
		t.Errorf("text:\n%s", text.String())
	}
}

// A wait behind a call that itself waited counts what that wait led to:
// C waits behind B, which waited behind A, so A and B are both reached
// through a slot, each marked with the wait it stands in for. A stretch
// of the waiter's own wait that no holder covers is not.
//
//	pid-000003  model A 0.5-2.0; exit 2.1
//	pid-000004  waits 0.5-2.0 behind A; model B 2.0-4.0; exit 4.1
//	pid-000002  waits 0.1-4.0 behind B; model C 4.0-5.0; exit 5.1
func TestTheTimeReachedThroughNestedSlotWaits(t *testing.T) {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "c", 0.01)
	b.Spawn("pid-000003", "pid-000001", "a", 0.02)
	b.Spawn("pid-000004", "pid-000001", "b", 0.03)
	b.Model("pid-000003", 0.5, 2.0, 10, 1) // A: seq 1
	b.Queued(0, 0)
	b.Model("pid-000004", 2.0, 4.0, 10, 1) // B: seq 3
	b.Queued(1500, 1)
	b.Model("pid-000002", 4.0, 5.0, 10, 1) // C
	b.Queued(3900, 3)
	b.Exit("pid-000003", 2.1, 0)
	b.Exit("pid-000004", 4.1, 0)
	b.Exit("pid-000002", 5.1, 0)
	b.Exit("pid-000001", 5.2, 0)
	r := load(t, writeRound(t, b))
	checkTimelines(t, r)
	cp := r.Summarize().CriticalPath
	near(t, "path sum", sum(cp.Classes), 5.2)
	near(t, "via slot", cp.ViaSlotS, 1.5+2.0)
	near(t, "C's own uncovered wait", cp.Classes[profile.WaitModelSlot], 0.4)
	got := map[string]string{}
	for _, e := range viaSlot(t, r) {
		got[e.Args["process"].(string)] = e.Args["slot_holder"].(string) + " for " + e.Args["slot_waiter"].(string)
	}
	if len(got) != 2 || got["pid-000003"] != "pid-000003 for pid-000004" || got["pid-000004"] != "pid-000004 for pid-000002" {
		t.Fatalf("via-slot spans: %v", got)
	}
}
