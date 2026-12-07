package profile

import (
	"fmt"
	"sort"
	"strings"
	"time"
)

// Cache classes: what came before a model call in its process, since its
// previous call. A call that follows several is put in the first that
// applies, in this order.
const (
	CacheFirstCall   = "first call"
	CacheCompaction  = "after compaction"
	CacheDelegation  = "after delegate_result"
	CacheLargeResult = "after large tool result"
	CacheOther       = "other"
)

// cacheClasses is the order classes are reported in.
var cacheClasses = []string{CacheFirstCall, CacheCompaction, CacheDelegation, CacheLargeResult, CacheOther}

// LargeResultBytes is the payload size past which a tool result counts as
// large for the cache classes.
const LargeResultBytes = 8 * 1024

// CacheClass is the cache hit rate of the calls in one class.
type CacheClass struct {
	Class        string  `json:"class"`
	Calls        int     `json:"calls"`
	PromptTokens int     `json:"prompt_tokens"`
	CachedTokens int     `json:"cached_tokens"`
	HitRate      float64 `json:"cache_hit_rate"`
}

type cacheMark struct {
	at   time.Time
	kind string
}

// addCacheMarks collects, per process, what can cost a call its cached
// prefix: a compaction (memory.compacted, which rewrites the history and the
// working-memory snapshot), a delegation's result coming back (delegate_result
// in the trace, or spawn_agent's result), and a tool result whose payload is
// over LargeResultBytes.
func (r *Round) addCacheMarks(rec *Records) {
	r.cacheMarks = map[string][]cacheMark{}
	add := func(pid string, at time.Time, kind string) {
		r.cacheMarks[pid] = append(r.cacheMarks[pid], cacheMark{at: at, kind: kind})
	}
	for _, event := range rec.Events {
		if event.Type == "memory.compacted" {
			add(event.ProcessID, event.Timestamp, CacheCompaction)
		}
	}
	for _, t := range rec.Trace {
		if t.Kind == "delegate_result" {
			add(t.PID, t.Time, CacheDelegation)
		}
	}
	for _, a := range rec.Artifacts {
		switch {
		case a.Type == "tool_result" && a.Metadata["tool"] == "spawn_agent":
			add(a.ProducerPID, a.CreatedAt, CacheDelegation)
		case (a.Type == "tool_result" || a.Type == "tool_error") && a.PayloadBytes > LargeResultBytes:
			add(a.ProducerPID, a.CreatedAt, CacheLargeResult)
		}
	}
	for _, marks := range r.cacheMarks {
		sort.SliceStable(marks, func(i, j int) bool { return marks[i].at.Before(marks[j].at) })
	}
}

// cacheClass is the class of a call that started at start, in a process
// whose previous call ended at after (zero for its first call).
func (r *Round) cacheClass(pid string, after, start time.Time) string {
	if after.IsZero() {
		return CacheFirstCall
	}
	seen := map[string]bool{}
	for _, m := range r.cacheMarks[pid] {
		if m.at.After(after) && !m.at.After(start) {
			seen[m.kind] = true
		}
	}
	for _, class := range cacheClasses[1:4] {
		if seen[class] {
			return class
		}
	}
	return CacheOther
}

// cacheByClass is the hit rate per class over the finished, error-free
// calls; classes with no call are left out. It is nil where nothing marks
// the calls (an artifact-only round).
func cacheByClass(calls []tokenCall) []CacheClass {
	by := map[string]*CacheClass{}
	for _, c := range calls {
		if c.failed || c.inFlight || c.cacheClass == "" {
			continue
		}
		k := by[c.cacheClass]
		if k == nil {
			k = &CacheClass{Class: c.cacheClass}
			by[c.cacheClass] = k
		}
		k.Calls++
		k.PromptTokens += c.prompt
		k.CachedTokens += c.cached
	}
	var out []CacheClass
	for _, class := range cacheClasses {
		if k := by[class]; k != nil {
			k.HitRate = round3(ratio(float64(k.CachedTokens), float64(k.PromptTokens)))
			out = append(out, *k)
		}
	}
	return out
}

func writeCacheClasses(classes []CacheClass) string {
	var parts []string
	for _, k := range classes {
		calls := "calls"
		if k.Calls == 1 {
			calls = "call"
		}
		parts = append(parts, fmt.Sprintf("%s %.0f%% (%d %s)", k.Class, 100*k.HitRate, k.Calls, calls))
	}
	return strings.Join(parts, ", ")
}
