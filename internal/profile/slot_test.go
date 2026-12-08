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
	if bytes.Contains(data, []byte("model_slot")) || bytes.Contains(data, []byte("queued")) {
		t.Errorf("summary mentions the slot: %s", data)
	}
}
