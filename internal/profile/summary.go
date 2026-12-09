package profile

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
	"text/tabwriter"
	"time"
)

// Group is a set of classes a counterfactual speeds up together.
type Group struct {
	Name    string   `json:"name"`
	Classes []string `json:"classes"`
}

// Groups are the counterfactual groups. GPU work includes polling while the
// card is busy: a faster card ends those polls sooner.
var Groups = []Group{
	{"model", []string{ModelCall}},
	{"gpu", []string{ToolGPU, ToolGPUUnmeasured, WaitPollGPU}},
	{"tool_other", []string{ToolOther, ToolVerify}},
	{"waiting", []string{WaitSleep, WaitBlocked, WaitBackoff, WaitChild, WaitAwait}},
	{"runtime", []string{RuntimePrefix}},
	{"step_unsplit", []string{StepPrefix}},
	{"model_slot", []string{WaitModelSlot}},
}

func (g Group) has(class string) bool {
	for _, c := range g.Classes {
		if class == c || (strings.HasSuffix(c, ".") && strings.HasPrefix(class, c)) {
			return true
		}
	}
	return false
}

// Factors are the speed-ups each counterfactual reports; 0 stands for the
// class taking no time at all.
var Factors = []float64{2, 4, 10, 0}

// Summary is the profiler's answer for one round.
type Summary struct {
	Source  string   `json:"source"`
	Missing []string `json:"missing_inputs"`
	Notes   []string `json:"notes"`
	Round   struct {
		Start time.Time `json:"start"`
		End   time.Time `json:"end"`
		WallS float64   `json:"wall_s"`
		Root  string    `json:"root"`
	} `json:"round"`
	Processes   []ProcessSummary `json:"processes"`
	Delegations []DelegationOut  `json:"delegations"`
	// CriticalPath attributes the round's wall time: its classes sum to it.
	CriticalPath struct {
		WallS     float64            `json:"wall_s"`
		Classes   map[string]float64 `json:"classes"`
		Groups    map[string]float64 `json:"groups"`
		ByProcess map[string]float64 `json:"by_process"`
		Handoff   float64            `json:"handoff_s"`
		Segments  int                `json:"segments"`
		// ViaSlotS is the path's time reached through slot waits: the
		// holders' calls that stand in for a wait (slotPath), and what
		// those calls' own slot waits led to. Its classes are counted
		// above as well. Wall minus ViaSlotS bounds from below the
		// round's wall with a slot for every call, service times held
		// fixed. Absent when no slot wait is on the path.
		ViaSlotS float64 `json:"via_slot_s,omitempty"`
	} `json:"critical_path"`
	// ProcessTime is every process's life by class, summed: several
	// processes alive at once count several times.
	ProcessTime map[string]float64 `json:"process_time"`
	// OffPath is the process time not on the critical path, by class.
	OffPath         map[string]float64 `json:"off_path"`
	Counterfactuals []Counterfactual   `json:"counterfactuals"`
	Card            CardSummary        `json:"card"`
	Model           ModelSummary       `json:"model"`
	// ModelTokens looks inside model time by tokens; an estimate.
	ModelTokens *TokenSplit `json:"model_tokens,omitempty"`
	// ModelSlot is the backend's slots in use, where a slot limiter was
	// on; absent otherwise.
	ModelSlot *SlotSummary `json:"model_slot,omitempty"`
}

// SlotSummary is the use of the backend's slots over the round, from the
// calls a slot limiter admitted.
type SlotSummary struct {
	// Calls the limiter admitted, and Queued those of them that waited.
	Calls  int `json:"calls"`
	Queued int `json:"queued"`
	// WaitS is their waits summed, MaxWaitS the longest.
	WaitS    float64 `json:"wait_s"`
	MaxWaitS float64 `json:"max_wait_s"`
	// BusyS is the time any model call was in flight; Utilization is it
	// over the round's wall time. With one slot it is the slot's use.
	BusyS       float64 `json:"busy_s"`
	Utilization float64 `json:"utilization"`
	// TimedCalls are the finished calls with the server's compute timing;
	// over them, ServerComputeS is its prompt and predicted time, and
	// ResidualS their latency less it: network, and any other client's
	// work at the server.
	TimedCalls     int     `json:"timed_calls,omitempty"`
	ServerComputeS float64 `json:"server_compute_s,omitempty"`
	ResidualS      float64 `json:"residual_s,omitempty"`
}

// ProcessSummary is one process's share.
type ProcessSummary struct {
	PID        string             `json:"pid"`
	Agent      string             `json:"agent"`
	Parent     string             `json:"parent,omitempty"`
	StartS     float64            `json:"start_s"`
	EndS       float64            `json:"end_s"`
	WallS      float64            `json:"wall_s"`
	Exited     bool               `json:"exited"`
	ExitCode   int                `json:"exit_code"`
	OnPathS    float64            `json:"on_path_s"`
	Classes    map[string]float64 `json:"classes"`
	ModelCalls int                `json:"model_calls"`
	// ExtraCalls counts model calls beyond a step's first, by reason:
	// retry, resend, repair, or unrecorded on ledgers from before calls
	// carried a reason (Ch 16 smoke-2).
	ExtraCalls map[string]int `json:"extra_calls,omitempty"`
	ToolCalls  int            `json:"tool_calls"`
	Steps      int            `json:"steps,omitempty"`
}

// DelegationOut is a DAG edge in round seconds.
type DelegationOut struct {
	Parent   string   `json:"parent"`
	Children []string `json:"children"`
	Agent    string   `json:"agent,omitempty"`
	StartS   float64  `json:"start_s"`
	EndS     float64  `json:"end_s"`
	Implicit bool     `json:"implicit,omitempty"`
	Via      string   `json:"via,omitempty"`
	Pairing  string   `json:"pairing,omitempty"`
	// StartEvent is the kernel event that started the child's run, where
	// the records name it.
	StartEvent string `json:"start_event,omitempty"`
	Async      bool   `json:"async,omitempty"`
	// JoinedS is where an async child's exit ended a wait of its parent's.
	JoinedS *float64 `json:"joined_s,omitempty"`
}

// Counterfactual is the round's time if one group were faster, Amdahl
// style: only its critical-path time shrinks, and the path is assumed to
// stay critical, so the saving is an upper bound.
type Counterfactual struct {
	Group   string   `json:"group"`
	OnPathS float64  `json:"on_path_s"`
	Share   float64  `json:"share"`
	Cases   []Speed  `json:"cases"`
	Classes []string `json:"classes"`
}

// Speed is one factor's outcome. Factor 0 is the group taking no time.
type Speed struct {
	Factor  float64 `json:"factor"`
	RoundS  float64 `json:"round_s"`
	SavedS  float64 `json:"saved_s"`
	Speedup float64 `json:"speedup"`
}

// CardSummary is the card's use over the round.
type CardSummary struct {
	BusySource  string  `json:"busy_source"`
	BusyS       float64 `json:"busy_s"`
	Utilization float64 `json:"utilization"`
	Runs        int     `json:"runs"`
	// PathWhileBusy is the critical path's classes while the card was busy.
	PathWhileBusy map[string]float64 `json:"path_while_busy,omitempty"`
	CardWatch     *CardWatchSummary  `json:"cardwatch,omitempty"`
	Exits         []TrainrunExit     `json:"trainrun_exits,omitempty"`
}

// CardWatchSummary is the sampler's own count, which has no times.
type CardWatchSummary struct {
	Samples            int     `json:"samples"`
	ActiveSamples      int     `json:"active_samples"`
	IntervalS          float64 `json:"interval_s"`
	GPUSecondsObserved float64 `json:"gpu_seconds_observed"`
	Utilization        float64 `json:"utilization"`
	Error              string  `json:"error,omitempty"`
}

// ModelSummary totals the model calls.
type ModelSummary struct {
	Calls            int     `json:"calls"`
	InFlight         int     `json:"in_flight"`
	Errors           int     `json:"errors"`
	PromptTokens     int     `json:"prompt_tokens"`
	CachedTokens     int     `json:"cached_tokens"`
	CompletionTokens int     `json:"completion_tokens"`
	WallS            float64 `json:"wall_s"`
	MedianS          float64 `json:"median_s"`
	P90S             float64 `json:"p90_s"`
}

// Summarize attributes the round's time.
func (r *Round) Summarize() *Summary {
	s := &Summary{Source: r.Source, Missing: nonNil(r.Missing), Notes: nonNil(r.Notes)}
	s.Round.Start, s.Round.End, s.Round.WallS, s.Round.Root = r.Start, r.End, round3(r.Wall()), r.Root
	rel := func(t time.Time) float64 { return round3(t.Sub(r.Start).Seconds()) }

	path := r.CriticalPath()
	cp := &s.CriticalPath
	cp.Classes, cp.Groups, cp.ByProcess = map[string]float64{}, map[string]float64{}, map[string]float64{}
	onPath := map[string][]Segment{}
	for _, seg := range path {
		d := seg.Seconds()
		cp.WallS += d
		cp.Classes[seg.Class] += d
		if seg.ViaSlot {
			cp.ViaSlotS += d
		}
		if seg.Handoff {
			cp.Handoff += d
		} else {
			cp.ByProcess[seg.PID] += d
			onPath[seg.PID] = append(onPath[seg.PID], seg)
		}
		for _, g := range Groups {
			if g.has(seg.Class) {
				cp.Groups[g.Name] += d
			}
		}
	}
	cp.Segments = len(path)

	s.ProcessTime, s.OffPath = map[string]float64{}, map[string]float64{}
	for _, pid := range r.Order {
		p := r.Processes[pid]
		ps := ProcessSummary{PID: pid, Agent: p.AgentID, Parent: p.Parent, StartS: rel(p.Start), EndS: rel(p.End), WallS: round3(p.End.Sub(p.Start).Seconds()),
			Exited: p.Exited, ExitCode: p.ExitCode, OnPathS: round3(cp.ByProcess[pid]), Classes: map[string]float64{},
			ModelCalls: p.ModelCalls, ToolCalls: p.ToolCalls, Steps: p.Steps, ExtraCalls: p.ExtraCalls}
		if ps.Agent == "" {
			ps.Agent = strings.TrimPrefix(p.Role, "agent:")
		}
		for _, seg := range r.Timeline(pid) {
			d := seg.Seconds()
			ps.Classes[seg.Class] += d
			s.ProcessTime[seg.Class] += d
			off := d - overlap(seg, onPath[pid])
			if off > 1e-9 {
				s.OffPath[seg.Class] += off
			}
		}
		roundMap(ps.Classes)
		s.Processes = append(s.Processes, ps)
	}
	for _, d := range r.Delegations {
		out := DelegationOut{Parent: d.Parent, Children: d.Children, Agent: d.Agent, StartS: rel(d.Start), EndS: rel(d.End), Implicit: d.Implicit,
			Via: d.Via, Pairing: d.Pairing, StartEvent: d.StartEvent, Async: d.Async}
		if !d.JoinedAt.IsZero() {
			joined := rel(d.JoinedAt)
			out.JoinedS = &joined
		}
		s.Delegations = append(s.Delegations, out)
	}

	wall := cp.WallS
	for _, g := range Groups {
		on := cp.Groups[g.Name]
		if on <= 0 {
			continue
		}
		c := Counterfactual{Group: g.Name, OnPathS: round3(on), Share: ratio(on, wall), Classes: g.Classes}
		for _, f := range Factors {
			saved := on
			if f > 0 {
				saved = on * (1 - 1/f)
			}
			c.Cases = append(c.Cases, Speed{Factor: f, RoundS: round3(wall - saved), SavedS: round3(saved), Speedup: round3(wall / (wall - saved))})
		}
		s.Counterfactuals = append(s.Counterfactuals, c)
	}

	card := &s.Card
	card.BusySource = r.Card.BusySource
	window := Interval{r.Start, r.End}
	for _, b := range r.Card.Busy {
		card.BusyS += intersect(b, window)
	}
	card.BusyS = round3(card.BusyS)
	card.Utilization = ratio(card.BusyS, r.Wall())
	card.Runs = len(r.Card.Exits)
	card.Exits = r.Card.Exits
	if len(r.Card.Busy) > 0 {
		card.PathWhileBusy = map[string]float64{}
		for _, seg := range path {
			for _, b := range r.Card.Busy {
				if d := intersect(b, Interval{seg.Start, seg.End}); d > 0 {
					card.PathWhileBusy[seg.Class] += d
				}
			}
		}
		roundMap(card.PathWhileBusy)
	}
	if w := r.Card.Watch; w != nil {
		cw := &CardWatchSummary{Samples: w.Samples, ActiveSamples: w.ActiveSamples, IntervalS: w.IntervalS, GPUSecondsObserved: w.GPUSecondsObserved}
		if w.Error != nil {
			cw.Error = *w.Error
		}
		span := r.Wall()
		if start, err := parseClock(w.Started); err == nil {
			if stop, err := parseClock(w.Stopped); err == nil && stop.After(start) {
				span = stop.Sub(start).Seconds()
			}
		}
		cw.Utilization = ratio(w.GPUSecondsObserved, span)
		card.CardWatch = cw
	}

	var latencies []float64
	for _, pid := range r.Order {
		for _, a := range r.Processes[pid].Activities {
			if a.Class != ModelCall {
				continue
			}
			s.Model.Calls++
			if a.Args["in_flight"] == true {
				s.Model.InFlight++
			}
			if a.Args["error"] == true {
				s.Model.Errors++
			}
			s.Model.PromptTokens += intArg(a.Args, "prompt_tokens")
			s.Model.CachedTokens += intArg(a.Args, "cached_tokens")
			s.Model.CompletionTokens += intArg(a.Args, "completion_tokens")
			d := a.End.Sub(a.Start).Seconds()
			s.Model.WallS += d
			latencies = append(latencies, d)
		}
	}
	sort.Float64s(latencies)
	s.ModelTokens = r.TokenSplit()
	s.ModelSlot = r.slotSummary()
	s.Model.WallS = round3(s.Model.WallS)
	s.Model.MedianS = round3(quantile(latencies, 0.5))
	s.Model.P90S = round3(quantile(latencies, 0.9))

	cp.WallS = round3(cp.WallS)
	cp.Handoff = round3(cp.Handoff)
	cp.ViaSlotS = round3(cp.ViaSlotS)
	roundMap(cp.Classes)
	roundMap(cp.Groups)
	roundMap(cp.ByProcess)
	roundMap(s.ProcessTime)
	roundMap(s.OffPath)
	return s
}

// WriteText prints the summary for people.
func (s *Summary) WriteText(w io.Writer) error {
	b := &strings.Builder{}
	source := "the kernel log, trace and model-call ledger"
	if s.Source == "artifacts" {
		source = "the artifact index alone"
	}
	fmt.Fprintf(b, "round %s, %s, root %s, from %s\n", s.Round.Start.UTC().Format(time.RFC3339), dur(s.Round.WallS), s.Round.Root, source)
	if len(s.Missing) > 0 {
		fmt.Fprintf(b, "missing: %s\n", strings.Join(s.Missing, "; "))
	}
	fmt.Fprintf(b, "\ncritical path (%d segments; %s of it handoffs between delegator and delegate)\n", s.CriticalPath.Segments, dur(s.CriticalPath.Handoff))
	tw := tabwriter.NewWriter(b, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprintln(tw, "class\ton path\tshare\toff path\t")
	for _, class := range sortedKeys(s.CriticalPath.Classes, s.OffPath) {
		fmt.Fprintf(tw, "%s\t%s\t%.1f%%\t%s\t\n", class, dur(s.CriticalPath.Classes[class]), 100*ratio(s.CriticalPath.Classes[class], s.CriticalPath.WallS), dur(s.OffPath[class]))
	}
	fmt.Fprintf(tw, "total\t%s\t100.0%%\t\t\n", dur(s.CriticalPath.WallS))
	tw.Flush()
	if s.CriticalPath.ViaSlotS > 0 {
		fmt.Fprintf(b, "%s of the path is reached through slot waits (calls that held a slot it waited for); wall less that, a lower bound with a slot for every call: %s\n",
			dur(s.CriticalPath.ViaSlotS), dur(s.CriticalPath.WallS-s.CriticalPath.ViaSlotS))
	}

	fmt.Fprintf(b, "\nprocesses\n")
	tw = tabwriter.NewWriter(b, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "pid\tagent\tparent\tstart\twall\ton path\tmodel calls\ttool calls\texit")
	for _, p := range s.Processes {
		exit := "-"
		if p.Exited {
			exit = fmt.Sprint(p.ExitCode)
		}
		calls := fmt.Sprint(p.ModelCalls)
		tools := fmt.Sprint(p.ToolCalls)
		if s.Source == "artifacts" {
			calls, tools = "-", fmt.Sprintf("%d steps", p.Steps)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", p.PID, p.Agent, p.Parent, dur(p.StartS), dur(p.WallS), dur(p.OnPathS), calls, tools, exit)
	}
	tw.Flush()

	fmt.Fprintf(b, "\nif a group were faster (critical path only; an upper bound on the saving)\n")
	tw = tabwriter.NewWriter(b, 0, 0, 2, ' ', tabwriter.AlignRight)
	fmt.Fprint(tw, "group\ton path\tshare\t")
	for _, f := range Factors {
		fmt.Fprintf(tw, "%s\t", factorName(f))
	}
	fmt.Fprintln(tw)
	for _, c := range s.Counterfactuals {
		fmt.Fprintf(tw, "%s\t%s\t%.1f%%\t", c.Group, dur(c.OnPathS), 100*c.Share)
		for _, k := range c.Cases {
			fmt.Fprintf(tw, "%s\t", dur(k.RoundS))
		}
		fmt.Fprintln(tw)
	}
	tw.Flush()

	fmt.Fprintf(b, "\ncard: ")
	if s.Card.BusySource == "" {
		fmt.Fprintf(b, "no card record places GPU work in time")
	} else {
		fmt.Fprintf(b, "busy %s of %s (%.1f%%), from %s records", dur(s.Card.BusyS), dur(s.Round.WallS), 100*s.Card.Utilization, s.Card.BusySource)
	}
	if cw := s.Card.CardWatch; cw != nil {
		fmt.Fprintf(b, "; cardwatch saw the round on the card in %d of %d samples, %s (%.1f%% of its span)", cw.ActiveSamples, cw.Samples, dur(cw.GPUSecondsObserved), 100*cw.Utilization)
	}
	fmt.Fprintln(b)
	if s.Model.Calls > 0 {
		fmt.Fprintf(b, "model: %d calls (%d in flight, %d errors), %s, median %s, p90 %s; %d prompt (%d cached) and %d completion tokens\n",
			s.Model.Calls, s.Model.InFlight, s.Model.Errors, dur(s.Model.WallS), dur(s.Model.MedianS), dur(s.Model.P90S), s.Model.PromptTokens, s.Model.CachedTokens, s.Model.CompletionTokens)
	}
	if s.ModelTokens != nil {
		s.ModelTokens.writeText(b)
	}
	if m := s.ModelSlot; m != nil {
		fmt.Fprintf(b, "model slot: busy %s of %s (%.1f%%); %d of %d calls waited for it, %s in all, longest %s",
			dur(m.BusyS), dur(s.Round.WallS), 100*m.Utilization, m.Queued, m.Calls, dur(m.WaitS), dur(m.MaxWaitS))
		if m.TimedCalls > 0 {
			fmt.Fprintf(b, "; over %d timed calls, server compute %s and %s outside it", m.TimedCalls, dur(m.ServerComputeS), dur(m.ResidualS))
		}
		fmt.Fprintln(b)
	}
	for _, note := range s.Notes {
		fmt.Fprintf(b, "note: %s\n", note)
	}
	_, err := io.WriteString(w, b.String())
	return err
}

// slotSummary is the slot's use, or nil where no limiter admitted a call.
func (r *Round) slotSummary() *SlotSummary {
	if len(r.slotCalls) == 0 {
		return nil
	}
	m := &SlotSummary{Calls: len(r.slotCalls)}
	for _, c := range r.slotCalls {
		wait := c.queued.Seconds()
		if wait > 0 {
			m.Queued++
		}
		m.WaitS += wait
		m.MaxWaitS = math.Max(m.MaxWaitS, wait)
		if c.finished && c.compute != nil {
			compute := (c.compute.PromptMS + c.compute.PredictedMS) / 1000
			m.TimedCalls++
			m.ServerComputeS += compute
			m.ResidualS += c.latency.Seconds() - compute
		}
	}
	var calls []Interval
	for _, pid := range r.Order {
		for _, a := range r.Processes[pid].Activities {
			if a.Class == ModelCall {
				calls = append(calls, Interval{a.Start, a.End})
			}
		}
	}
	window := Interval{r.Start, r.End}
	for _, busy := range union(calls) {
		m.BusyS += intersect(busy, window)
	}
	m.Utilization = ratio(m.BusyS, r.Wall())
	m.WaitS, m.MaxWaitS, m.BusyS = round3(m.WaitS), round3(m.MaxWaitS), round3(m.BusyS)
	m.ServerComputeS, m.ResidualS = round3(m.ServerComputeS), round3(m.ResidualS)
	return m
}

func factorName(f float64) string {
	if f == 0 {
		return "removed"
	}
	return fmt.Sprintf("%gx", f)
}

func dur(seconds float64) string {
	switch {
	case seconds >= 3600:
		return fmt.Sprintf("%dh%02dm", int(seconds/3600), int(math.Mod(seconds, 3600)/60))
	case seconds >= 60:
		return fmt.Sprintf("%dm%02ds", int(seconds/60), int(math.Mod(seconds, 60)))
	case seconds >= 10:
		return fmt.Sprintf("%.0fs", seconds)
	}
	return fmt.Sprintf("%.2fs", seconds)
}

func sortedKeys(maps ...map[string]float64) []string {
	seen := map[string]bool{}
	var out []string
	for _, m := range maps {
		for k := range m {
			if !seen[k] {
				seen[k] = true
				out = append(out, k)
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		a, b := maps[0][out[i]], maps[0][out[j]]
		if a != b {
			return a > b
		}
		return out[i] < out[j]
	})
	return out
}

func overlap(s Segment, list []Segment) float64 {
	total := 0.0
	for _, o := range list {
		total += intersect(Interval{s.Start, s.End}, Interval{o.Start, o.End})
	}
	return total
}

func intersect(a, b Interval) float64 {
	start, end := maxTime(a.Start, b.Start), minTime(a.End, b.End)
	if !end.After(start) {
		return 0
	}
	return end.Sub(start).Seconds()
}

func quantile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	return sorted[int(math.Round(q*float64(len(sorted)-1)))]
}

func intArg(args map[string]any, key string) int {
	switch v := args[key].(type) {
	case int:
		return v
	case int64:
		return int(v)
	case float64:
		return int(v)
	}
	return 0
}

func ratio(a, b float64) float64 {
	if b <= 0 {
		return 0
	}
	return round3(a / b)
}

func round3(v float64) float64 { return math.Round(v*1000) / 1000 }

func roundMap(m map[string]float64) {
	for k, v := range m {
		m[k] = round3(v)
	}
}

func nonNil(list []string) []string {
	if list == nil {
		return []string{}
	}
	return list
}
