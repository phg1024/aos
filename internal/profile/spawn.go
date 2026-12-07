package profile

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"time"
)

var agentIDRE = regexp.MustCompile(`\bagent_id=(\S+)`)

// foldSpawns makes every spawn_agent call a child edge. spawn_agent runs
// through the same delegate handler as a delegate, so the trace usually
// holds a delegation window inside the call; either way the child is
// paired with the call, by a record naming its pid where there is one,
// else by agent name and order.
//
// A call that returned only once its child had ended blocked on it: the
// call becomes the parent's wait on the child (waiting.child), and the path
// follows the child. A call that returned while its child still ran is
// async: the call stays the parent's own tool time, the child runs off the
// path, and resolveJoins decides whether a later wait of the parent's was
// the edge.
func (r *Round) foldSpawns(rec *Records) {
	results := r.spawnResults(rec)
	named := map[string]bool{}
	for _, d := range r.Delegations {
		for _, c := range d.Children {
			named[c] = true
		}
	}
	for _, pid := range sortedPIDs(r.Processes) {
		p := r.Processes[pid]
		drop := map[int]bool{}
		for i := range p.Activities {
			a := &p.Activities[i]
			if a.Name != "spawn_agent" || !strings.HasPrefix(a.Class, "tool.") {
				continue
			}
			agent := ""
			if m := agentIDRE.FindStringSubmatch(a.Detail); m != nil {
				agent = m[1]
			}
			// A delegation window inside the call is the handler's own record.
			window, delegation := -1, -1
			for j, w := range p.Activities {
				if w.Class == WaitChild && !w.Start.Before(a.Start) && !w.End.After(a.End) {
					window = j
					break
				}
			}
			var children []string
			pairing := ""
			if window >= 0 {
				children, pairing = p.Activities[window].Children, PairDelegateResult
				delegation = r.delegationAt(pid, p.Activities[window].Start)
				if delegation >= 0 && r.Delegations[delegation].Pairing != "" {
					pairing = r.Delegations[delegation].Pairing
				}
			}
			if len(children) == 0 {
				var child string
				child, pairing = r.spawnChild(p, *a, agent, results, named)
				if child != "" {
					children = []string{child}
				}
			}
			if len(children) == 0 {
				r.Notes = append(r.Notes, fmt.Sprintf("%s: a spawn_agent call at %s names no child the records show; it stays a tool call", pid, a.Start.UTC().Format(time.RFC3339)))
				continue
			}
			for _, c := range children {
				named[c] = true
			}
			if agent == "" {
				agent = r.Processes[children[len(children)-1]].AgentID
			}
			end := time.Time{}
			for _, c := range children {
				end = maxTime(end, r.Processes[c].End)
			}
			if window >= 0 {
				drop[window] = true
			}
			d := Delegation{Parent: pid, Children: children, Agent: agent, Start: a.Start, End: a.End, Via: "spawn_agent", Pairing: pairing}
			if end.After(a.End) {
				d.Async = true
			} else {
				*a = Activity{Class: WaitChild, Name: agent, Detail: a.Detail, Start: a.Start, End: a.End, Children: children}
			}
			if delegation >= 0 {
				d.StartEvent = r.Delegations[delegation].StartEvent
				r.Delegations[delegation] = d
			} else {
				r.Delegations = append(r.Delegations, d)
			}
		}
		if len(drop) > 0 {
			kept := p.Activities[:0]
			for i, a := range p.Activities {
				if !drop[i] {
					kept = append(kept, a)
				}
			}
			p.Activities = kept
		}
	}
}

// spawnResults are the spawn_agent results whose payload names the child,
// by their maker.
func (r *Round) spawnResults(rec *Records) map[string][]spawnResult {
	out := map[string][]spawnResult{}
	for _, a := range rec.Artifacts {
		if a.Type != "tool_result" || a.Metadata["tool"] != "spawn_agent" {
			continue
		}
		if info, ok := rec.Payloads[a.ID]; ok && info.SpawnedPID != "" {
			out[a.ProducerPID] = append(out[a.ProducerPID], spawnResult{at: a.CreatedAt, child: info.SpawnedPID})
		}
	}
	return out
}

type spawnResult struct {
	at    time.Time
	child string
}

// spawnChild pairs a spawn_agent call with its child: the call's result
// naming the pid; then the
// process.spawned record naming the parent, with the spawn inside the call; then
// the parent's first child of that agent spawned after the call began.
func (r *Round) spawnChild(p *Process, call Activity, agent string, results map[string][]spawnResult, named map[string]bool) (string, string) {
	// The result is written as the call returns: within a second of the
	// trace's end of the call.
	for _, res := range results[p.PID] {
		if !res.at.Before(call.Start) && !res.at.After(call.End.Add(time.Second)) && !named[res.child] {
			if _, ok := r.Processes[res.child]; ok {
				return res.child, PairSpawnResult
			}
		}
	}
	var children []*Process
	for _, pid := range sortedPIDs(r.Processes) {
		if c := r.Processes[pid]; c.Parent == p.PID && !named[pid] {
			children = append(children, c)
		}
	}
	sort.SliceStable(children, func(i, j int) bool { return children[i].Start.Before(children[j].Start) })
	for _, c := range children {
		if !c.Start.Before(call.Start) && !c.Start.After(call.End) && (agent == "" || c.AgentID == agent) {
			return c.PID, PairSpawnRecord
		}
	}
	for _, c := range children {
		if agent != "" && c.AgentID == agent && !c.Start.Before(call.Start) {
			return c.PID, PairAgentOrder
		}
	}
	return "", ""
}

func (r *Round) delegationAt(parent string, start time.Time) int {
	for i, d := range r.Delegations {
		if d.Parent == parent && d.Start.Equal(start) {
			return i
		}
	}
	return -1
}

// foldArtifactSpawns is foldSpawns for an artifact-only round: a
// spawn_agent result is a delegate result whose window opens at the
// parent's last checkpoint before the child's first record, unless the
// child outlived it (async).
func (r *Round) foldArtifactSpawns(rec *Records, checkpoints map[string][]time.Time) {
	named := map[string]bool{}
	for _, d := range r.Delegations {
		for _, c := range d.Children {
			named[c] = true
		}
	}
	for _, a := range rec.Artifacts {
		if a.Type != "tool_result" || a.Metadata["tool"] != "spawn_agent" {
			continue
		}
		child := rec.Payloads[a.ID].SpawnedPID
		c, ok := r.Processes[child]
		parent, okParent := r.Processes[a.ProducerPID]
		if !ok || !okParent || named[child] {
			continue
		}
		named[child] = true
		c.Parent = a.ProducerPID
		start := parent.Start
		for _, t := range checkpoints[a.ProducerPID] {
			if t.After(c.Start) {
				break
			}
			start = t
		}
		if c.End.After(a.CreatedAt) {
			r.Delegations = append(r.Delegations, Delegation{Parent: a.ProducerPID, Children: []string{child}, Agent: c.AgentID, Start: start, End: a.CreatedAt,
				Via: "spawn_agent", Pairing: PairSpawnResult, Async: true})
			continue
		}
		c.Start = start
		r.addDelegation(a.ProducerPID, child, c.AgentID, start, a.CreatedAt, PairSpawnResult)
		d := &r.Delegations[len(r.Delegations)-1]
		d.Via = "spawn_agent"
	}
}

// resolveJoins decides, for each async spawn, whether a later wait of the
// parent's was the edge: the child's exit falls inside one of the parent's
// own waits (a sleep or poll, a parked stretch, a backoff), so the parent
// was idle until the child ended. Then the critical path follows the child
// from the call to its exit. Otherwise the child runs off the path.
func (r *Round) resolveJoins() {
	for i := range r.Delegations {
		d := &r.Delegations[i]
		if !d.Async {
			continue
		}
		end := time.Time{}
		for _, c := range d.Children {
			end = maxTime(end, r.Processes[c].End)
		}
		joined := false
		for _, s := range r.Timeline(d.Parent) {
			if s.Start.Before(end) && !s.End.Before(end) {
				joined = strings.HasPrefix(s.Class, "waiting.") && s.Class != WaitChild
				break
			}
		}
		if joined {
			d.JoinedAt = end
			r.Notes = append(r.Notes, fmt.Sprintf("%s: spawn_agent returned while %s ran; its exit ended a wait of the parent's, so the path follows it", d.Parent, strings.Join(d.Children, ",")))
		} else {
			r.Notes = append(r.Notes, fmt.Sprintf("%s: spawn_agent returned while %s ran; no wait of the parent's ended with it, so it runs off the path", d.Parent, strings.Join(d.Children, ",")))
		}
	}
}
