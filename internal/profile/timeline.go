package profile

import (
	"sort"
	"strings"
	"time"
)

// Segment is a stretch of one process's time with one class. A process's
// timeline is a gapless run of segments from its start to its end.
type Segment struct {
	PID      string
	Class    string
	Name     string
	Detail   string
	Start    time.Time
	End      time.Time
	Children []string
	Args     map[string]any
	// Handoff marks a critical-path stretch between a delegator's wait and
	// its delegate's life (spawning it, taking its result): it is the
	// engine's, not the delegator's own time.
	Handoff bool
	// ViaSlot marks a critical-path segment slotPath put in place of a
	// slot wait: a call of SlotHolder's that held the slot SlotWaiter
	// waited for, or what that call's own slot wait led to. With slots
	// enough for every call, none of it would have been on the path.
	ViaSlot    bool
	SlotHolder string
	SlotWaiter string
}

// Seconds is the segment's length.
func (s Segment) Seconds() float64 { return s.End.Sub(s.Start).Seconds() }

// Timeline is pid's life as classed segments: its activities, with tool
// calls split by the card where it says so, and the gaps between them
// classed by the runtime records in them.
func (r *Round) Timeline(pid string) []Segment {
	if segs, ok := r.timelines[pid]; ok {
		return segs
	}
	p, ok := r.Processes[pid]
	if !ok {
		return nil
	}
	var segs []Segment
	cursor := p.Start
	for _, a := range p.Activities {
		if a.Start.After(cursor) {
			segs = append(segs, gapSegments(pid, cursor, a.Start, p.Marks)...)
		}
		segs = append(segs, r.splitByCard(pid, a)...)
		cursor = a.End
	}
	if p.End.After(cursor) {
		segs = append(segs, gapSegments(pid, cursor, p.End, p.Marks)...)
	}
	if r.timelines == nil {
		r.timelines = map[string][]Segment{}
	}
	r.timelines[pid] = segs
	return segs
}

// splitByCard classes an activity's time. A trainrun call is tool.gpu while
// the card held a run and tool.other around it; a sleep or poll is
// waiting.poll_gpu while the card was busy and waiting.sleep otherwise.
// With no card record at all, a trainrun call is tool.gpu_unmeasured.
func (r *Round) splitByCard(pid string, a Activity) []Segment {
	base := Segment{PID: pid, Class: a.Class, Name: a.Name, Detail: a.Detail, Start: a.Start, End: a.End, Children: a.Children, Args: a.Args}
	if a.Name == "" {
		base.Name = a.Class
	}
	if !strings.HasPrefix(a.Class, "tool.") {
		return []Segment{base}
	}
	busy, idle := ToolGPU, ToolOther
	switch a.Kind {
	case "trainrun":
		if r.Card.BusySource == "" {
			base.Class = ToolGPUUnmeasured
			return []Segment{base}
		}
	case "sleep":
		busy, idle = WaitPollGPU, WaitSleep
	default:
		return []Segment{base}
	}
	var out []Segment
	cursor := a.Start
	emit := func(class string, start, end time.Time) {
		if !end.After(start) {
			return
		}
		s := base
		s.Class, s.Start, s.End = class, start, end
		out = append(out, s)
	}
	for _, b := range r.Card.Busy {
		if !b.End.After(cursor) || !b.Start.Before(a.End) {
			continue
		}
		start, end := maxTime(b.Start, cursor), minTime(b.End, a.End)
		emit(idle, cursor, start)
		emit(busy, start, end)
		cursor = end
	}
	emit(idle, cursor, a.End)
	return out
}

// gapSegments classes [from, to], where no activity of pid was running.
// A backend retry's delay is waiting.backoff. The rest is runtime up to the
// last runtime record in it, and unaccounted after it: a record shows the
// runtime was working until then, nothing shows what came after. Each
// stretch of runtime is named by the record that ends it (runtime.checkpoint
// up to a checkpoint), the weightiest kind where several end it at once.
func gapSegments(pid string, from, to time.Time, marks []Mark) []Segment {
	if !to.After(from) {
		return nil
	}
	var out []Segment
	cursor := from
	for _, m := range marks {
		if m.Kind != "backoff" || m.Time.Before(cursor) || !m.Time.Before(to) {
			continue
		}
		out = append(out, runtimeSegments(pid, cursor, m.Time, marks)...)
		end := minTime(m.Time.Add(m.Delay), to)
		if end.After(m.Time) {
			out = append(out, Segment{PID: pid, Class: WaitBackoff, Name: "backoff", Start: m.Time, End: end})
		}
		cursor = maxTime(cursor, end)
	}
	return append(out, runtimeSegments(pid, cursor, to, marks)...)
}

func runtimeSegments(pid string, from, to time.Time, marks []Mark) []Segment {
	if !to.After(from) {
		return nil
	}
	rank := map[string]int{}
	for i, k := range runtimeOrder {
		rank[k] = i + 1
	}
	weight := func(kind string) int {
		if n, ok := rank[kind]; ok {
			return n
		}
		return len(runtimeOrder) + 1
	}
	var out []Segment
	cursor := from
	for i := 0; i < len(marks); {
		m := marks[i]
		if m.Kind == "backoff" || !m.Time.After(cursor) || m.Time.After(to) {
			i++
			continue
		}
		// Every record at this instant; the weightiest names the stretch.
		kind := m.Kind
		j := i + 1
		for ; j < len(marks) && marks[j].Time.Equal(m.Time); j++ {
			if marks[j].Kind != "backoff" && weight(marks[j].Kind) < weight(kind) {
				kind = marks[j].Kind
			}
		}
		class := RuntimePrefix + kind
		if n := len(out); n > 0 && out[n-1].Class == class {
			out[n-1].End = m.Time
		} else {
			out = append(out, Segment{PID: pid, Class: class, Name: class, Start: cursor, End: m.Time})
		}
		cursor = m.Time
		i = j
	}
	if to.After(cursor) {
		out = append(out, Segment{PID: pid, Class: Unaccounted, Name: Unaccounted, Start: cursor, End: to})
	}
	return out
}

// CriticalPath is the chain of segments the round's end waited on. AOS's
// delegations are synchronous (the delegator's step blocks until its
// delegate returns), so the round's DAG is a tree of delegation windows,
// and the path is the root's timeline with every wait on a delegate
// replaced by that delegate's own path through the window. The stretches
// of a window outside its delegates' lives are handoffs, classed like any
// gap by the runtime records in them.
//
// Where delegates ran at once, a wait on them follows the one that ended
// last (waitedChildren). A model call's wait for a backend slot is
// replaced by the call that held the slot (slotPath): the edge is the
// slot, not the caller's own work.
func (r *Round) CriticalPath() []Segment {
	return r.pathIn([]string{r.Root}, r.Start, r.End, r.Root, 0)
}

func (r *Round) pathIn(pids []string, from, to time.Time, owner string, depth int) []Segment {
	var segs []Segment
	var marks []Mark
	if p, ok := r.Processes[owner]; ok {
		marks = append(marks, p.Marks...)
	}
	for _, pid := range pids {
		if p, ok := r.Processes[pid]; ok && pid != owner {
			marks = append(marks, p.Marks...)
		}
		for _, s := range r.Timeline(pid) {
			if s, ok := clip(s, from, to); ok {
				segs = append(segs, s)
			}
		}
	}
	sort.SliceStable(marks, func(i, j int) bool { return marks[i].Time.Before(marks[j].Time) })
	sort.SliceStable(segs, func(i, j int) bool { return segs[i].Start.Before(segs[j].Start) })
	// Async spawns these processes made whose child's exit a later wait of
	// theirs waited for: from the call to that exit, the path is the child's.
	var joins []Delegation
	for _, d := range r.Delegations {
		if d.Async && !d.JoinedAt.IsZero() && contains(pids, d.Parent) && !d.Start.Before(from) && d.JoinedAt.Before(to) {
			joins = append(joins, d)
		}
	}
	sort.Slice(joins, func(i, j int) bool { return joins[i].Start.Before(joins[j].Start) })
	joins = undominated(joins)
	var out []Segment
	cursor := from
	handoff := func(start, end time.Time) {
		for _, g := range gapSegments(owner, start, end, marks) {
			g.Handoff = true
			out = append(out, g)
		}
	}
	for _, s := range segs {
		if s.Start.Before(cursor) {
			s.Start = cursor
			if !s.End.After(s.Start) {
				continue
			}
		}
		if s.Start.After(cursor) {
			handoff(cursor, s.Start)
		}
		if len(joins) > 0 && joins[0].Parent == s.PID && !joins[0].Start.Before(s.Start) && joins[0].Start.Before(s.End) {
			j := joins[0]
			joins = joins[1:]
			if j.Start.After(s.Start) {
				before := s
				before.End = j.Start
				out = append(out, before)
			}
			out = append(out, r.pathIn(j.Children, j.Start, j.JoinedAt, s.PID, depth+1)...)
			cursor = j.JoinedAt
			for len(joins) > 0 && joins[0].Start.Before(cursor) {
				joins = joins[1:] // a spawn the joined child's span covers is off the path
			}
			if s.End.After(cursor) {
				s.Start = cursor
				out = append(out, s)
				cursor = s.End
			}
			continue
		}
		if s.Class == WaitChild && len(s.Children) > 0 && depth < 64 {
			out = append(out, r.pathIn(r.waitedChildren(s), s.Start, s.End, s.PID, depth+1)...)
		} else if s.Class == WaitModelSlot {
			out = append(out, r.slotPath(s, depth)...)
		} else {
			out = append(out, s)
		}
		cursor = s.End
	}
	if to.After(cursor) {
		handoff(cursor, to)
	}
	return out
}

// undominated drops each join a later one of the same parent dominates:
// one spawned while it ran that ended after it. The parent waited on past
// the first child's exit for the second (one await_agents for both, or a
// later wait), so the path follows the second, the child that ended last.
// joins is sorted by start.
func undominated(joins []Delegation) []Delegation {
	var out []Delegation
	for i, j := range joins {
		dominated := false
		for _, k := range joins[i+1:] {
			if k.Parent == j.Parent && k.Start.Before(j.JoinedAt) && k.JoinedAt.After(j.JoinedAt) {
				dominated = true
				break
			}
		}
		if !dominated {
			out = append(out, j)
		}
	}
	return out
}

// waitedChildren are the children a wait's path goes through: all of them
// where their lives do not overlap (one after another, as synchronous
// delegation runs them), else the one that ended last by the wait's end,
// which is what the wait ended on.
func (r *Round) waitedChildren(s Segment) []string {
	if len(s.Children) < 2 {
		return s.Children
	}
	var lives []Interval
	for _, c := range s.Children {
		if p, ok := r.Processes[c]; ok {
			lives = append(lives, Interval{p.Start, p.End})
		}
	}
	sort.Slice(lives, func(i, j int) bool { return lives[i].Start.Before(lives[j].Start) })
	concurrent := false
	for i := 1; i < len(lives); i++ {
		if lives[i].Start.Before(lives[i-1].End) {
			concurrent = true
		}
	}
	if !concurrent {
		return s.Children
	}
	last, lastEnd := "", time.Time{}
	for _, c := range s.Children {
		p, ok := r.Processes[c]
		if !ok || p.End.After(s.End) {
			continue
		}
		if last == "" || p.End.After(lastEnd) {
			last, lastEnd = c, p.End
		}
	}
	if last == "" {
		return s.Children
	}
	return []string{last}
}

// slotPath is the path through a slot wait: the timeline of the call it
// waited behind, over the wait, and where that call was itself waiting for
// the slot, the call it waited behind, and so on. Stretches no holder
// call covers stay the wait itself. Everything else it returns is marked
// ViaSlot, with the holder and the waiter of the innermost wait it stands
// in for.
func (r *Round) slotPath(s Segment, depth int) []Segment {
	behind := intArg(s.Args, "queued_behind")
	holder, ok := r.callPID[behind]
	if behind == 0 || !ok || depth >= 64 {
		return []Segment{s}
	}
	var out []Segment
	cursor := s.Start
	rest := func(end time.Time) {
		if end.After(cursor) {
			gap := s
			gap.Start, gap.End = cursor, end
			out = append(out, gap)
		}
	}
	for _, h := range r.Timeline(holder) {
		h, ok := clip(h, cursor, s.End)
		if !ok || (h.Class != ModelCall && h.Class != WaitModelSlot) {
			// Only the holder's call, and its own wait for the slot, held
			// the slot up.
			continue
		}
		rest(h.Start)
		var via []Segment
		if h.Class == WaitModelSlot {
			via = r.slotPath(h, depth+1)
		} else {
			via = []Segment{h}
		}
		for _, v := range via {
			if !v.ViaSlot {
				v.ViaSlot, v.SlotHolder, v.SlotWaiter = true, holder, s.PID
			}
			out = append(out, v)
		}
		cursor = h.End
	}
	rest(s.End)
	return out
}

func clip(s Segment, from, to time.Time) (Segment, bool) {
	s.Start, s.End = maxTime(s.Start, from), minTime(s.End, to)
	return s, s.End.After(s.Start)
}

func maxTime(a, b time.Time) time.Time {
	if a.After(b) {
		return a
	}
	return b
}

func minTime(a, b time.Time) time.Time {
	if a.Before(b) {
		return a
	}
	return b
}
