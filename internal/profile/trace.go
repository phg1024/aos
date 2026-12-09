package profile

import (
	"encoding/json"
	"io"
	"strconv"
	"strings"
	"time"
)

// TraceEvent is one event of the Chrome trace-event format, which Perfetto
// (ui.perfetto.dev) and chrome://tracing open.
type TraceEvent struct {
	Name string         `json:"name"`
	Cat  string         `json:"cat,omitempty"`
	Ph   string         `json:"ph"`
	TS   float64        `json:"ts"`
	Dur  *float64       `json:"dur,omitempty"`
	PID  int            `json:"pid"`
	TID  int            `json:"tid"`
	S    string         `json:"s,omitempty"`
	Args map[string]any `json:"args,omitempty"`
}

// Trace process ids: the round's agents, and the card.
const (
	tracePIDRound = 1
	tracePIDCard  = 2
	// traceTIDPath is the critical-path track.
	traceTIDPath = 0
)

// TraceOptions shape the trace.
type TraceOptions struct {
	// Args puts each call's argument text (its first 120 characters, as the
	// records keep it) on its span. It is off by default: arguments carry
	// paths and text the agents wrote, which the profile does not need.
	Args bool
}

// Trace is the round as trace events: one track per agent process holding
// its timeline (model calls, tools, waits, runtime and unaccounted time), a
// critical-path track, instant events for runtime records, and a card-busy
// counter. Times are microseconds from the round's start. Spans carry a
// tool's name, never its arguments, unless opts.Args.
func (r *Round) Trace(opts TraceOptions) []TraceEvent {
	us := func(t time.Time) float64 { return float64(t.Sub(r.Start).Microseconds()) }
	durOf := func(a, b time.Time) *float64 {
		d := float64(b.Sub(a).Microseconds())
		return &d
	}
	events := []TraceEvent{
		{Name: "process_name", Ph: "M", PID: tracePIDRound, Args: map[string]any{"name": "aos round (" + r.Source + " records)"}},
		{Name: "process_sort_index", Ph: "M", PID: tracePIDRound, Args: map[string]any{"sort_index": 0}},
		{Name: "thread_name", Ph: "M", PID: tracePIDRound, TID: traceTIDPath, Args: map[string]any{"name": "critical path"}},
		{Name: "thread_sort_index", Ph: "M", PID: tracePIDRound, TID: traceTIDPath, Args: map[string]any{"sort_index": -1}},
	}
	for i, pid := range r.Order {
		p := r.Processes[pid]
		tid := pidNumber(pid, 1000+i)
		events = append(events,
			TraceEvent{Name: "thread_name", Ph: "M", PID: tracePIDRound, TID: tid, Args: map[string]any{"name": p.Label()}},
			TraceEvent{Name: "thread_sort_index", Ph: "M", PID: tracePIDRound, TID: tid, Args: map[string]any{"sort_index": i}})
		for _, s := range r.Timeline(pid) {
			args := map[string]any{"class": s.Class}
			for k, v := range s.Args {
				args[k] = v
			}
			if opts.Args && s.Detail != "" {
				args["call"] = s.Detail
			}
			if len(s.Children) > 0 {
				args["delegates"] = strings.Join(s.Children, ",")
			}
			events = append(events, TraceEvent{Name: s.Name, Cat: s.Class, Ph: "X", TS: us(s.Start), Dur: durOf(s.Start, s.End), PID: tracePIDRound, TID: tid, Args: args})
		}
		for _, m := range p.Marks {
			if m.Time.Before(r.Start) || m.Time.After(r.End) {
				continue
			}
			events = append(events, TraceEvent{Name: m.Kind, Cat: "mark", Ph: "i", S: "t", TS: us(m.Time), PID: tracePIDRound, TID: tid})
		}
	}
	for _, s := range r.CriticalPath() {
		args := map[string]any{"class": s.Class, "process": s.PID}
		if s.Handoff {
			args["handoff"] = true
		}
		if s.ViaSlot {
			args["via"], args["slot_holder"], args["slot_waiter"] = "slot", s.SlotHolder, s.SlotWaiter
		}
		events = append(events, TraceEvent{Name: s.Class, Cat: "critical_path", Ph: "X", TS: us(s.Start), Dur: durOf(s.Start, s.End), PID: tracePIDRound, TID: traceTIDPath, Args: args})
	}

	events = append(events,
		TraceEvent{Name: "process_name", Ph: "M", PID: tracePIDCard, Args: map[string]any{"name": "card"}},
		TraceEvent{Name: "process_sort_index", Ph: "M", PID: tracePIDCard, Args: map[string]any{"sort_index": 1}})
	counter := func(at time.Time, busy int) {
		events = append(events, TraceEvent{Name: "card busy (" + r.Card.BusySource + ")", Ph: "C", TS: us(at), PID: tracePIDCard, Args: map[string]any{"busy": busy}})
	}
	if len(r.Card.Busy) > 0 {
		counter(r.Start, 0)
		for _, b := range r.Card.Busy {
			counter(b.Start, 1)
			counter(b.End, 0)
		}
	}
	return events
}

// WriteTrace writes the trace as a JSON object Perfetto opens.
func (r *Round) WriteTrace(w io.Writer, opts TraceOptions) error {
	enc := json.NewEncoder(w)
	return enc.Encode(map[string]any{
		"traceEvents":     r.Trace(opts),
		"displayTimeUnit": "ms",
		"otherData":       map[string]any{"round_start": r.Start.UTC().Format(time.RFC3339Nano), "source": r.Source},
	})
}

// pidNumber is the number in a kernel pid (pid-000003 is 3), or fallback.
func pidNumber(pid string, fallback int) int {
	if n, err := strconv.Atoi(strings.TrimLeft(strings.TrimPrefix(pid, "pid-"), "0")); err == nil && n > 0 {
		return n
	}
	return fallback
}
