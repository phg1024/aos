package profile

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"time"
)

// TokenSplit looks inside model time with the token counts the calls
// ledger keeps: per round and per agent, the calls and their latency, the
// tokens and the cache hit rate, an estimated split of latency into a
// fixed part, a prefill-like part (per uncached prompt token) and a
// decode-like part (per completion token), and how each run's prompt grew
// over its steps.
type TokenSplit struct {
	// Estimate says what the fit is and is not.
	Estimate string         `json:"estimate"`
	Round    TokenStats     `json:"round"`
	ByAgent  []TokenStats   `json:"by_agent"`
	Growth   []PromptGrowth `json:"prompt_growth"`
}

// TokenStats are one set of calls.
type TokenStats struct {
	Agent            string   `json:"agent,omitempty"`
	PIDs             []string `json:"pids,omitempty"`
	Calls            int      `json:"calls"`
	TotalS           float64  `json:"total_s"`
	MedianS          float64  `json:"median_s"`
	PromptTokens     int      `json:"prompt_tokens"`
	CachedTokens     int      `json:"cached_tokens"`
	CompletionTokens int      `json:"completion_tokens"`
	// CacheHitRate is cached / prompt tokens.
	CacheHitRate float64 `json:"cache_hit_rate"`
	Fit          *Fit    `json:"fit,omitempty"`
	// NoFit says why there is no fit.
	NoFit string `json:"no_fit,omitempty"`
	// FirstToken is measured, where streamed calls recorded their first
	// token.
	FirstToken *FirstTokenSplit `json:"first_token,omitempty"`
	// Reasoning splits completion into reasoning and visible output, where
	// calls show their reasoning.
	Reasoning *ReasoningSplit `json:"reasoning,omitempty"`
	// CacheByClass is the cache hit rate by what came before each call in
	// its process (cacheClasses); a round with only its artifacts has none.
	CacheByClass []CacheClass `json:"cache_by_class,omitempty"`
}

// FirstTokenSplit is measured, not fitted: over the finished, error-free
// calls that recorded a first token, their time before it (queue and
// prefill) and after it (decode).
type FirstTokenSplit struct {
	N       int     `json:"n"`
	TotalS  float64 `json:"total_s"`
	BeforeS float64 `json:"before_first_token_s"`
	AfterS  float64 `json:"after_first_token_s"`
	// Share is BeforeS / TotalS.
	Share   float64 `json:"before_share"`
	MedianS float64 `json:"median_first_token_s"`
}

// Fit is the least-squares fit latency_s ≈ a + b·uncached_prompt_tokens +
// c·completion_tokens over the finished calls without an error, and the
// share of their time each term implies. With an intercept the fitted
// values sum to the latencies, so the shares sum to 1; a negative
// coefficient makes the split meaningless, and Caveat says so.
type Fit struct {
	N            int     `json:"n"`
	A            float64 `json:"a_s"`
	B            float64 `json:"b_s_per_uncached_prompt_token"`
	C            float64 `json:"c_s_per_completion_token"`
	R2           float64 `json:"r2"`
	FixedShare   float64 `json:"fixed_share"`
	PrefillShare float64 `json:"prefill_share"`
	DecodeShare  float64 `json:"decode_share"`
	Caveat       string  `json:"caveat,omitempty"`
}

// PromptGrowth is one run's (process's) context growth: the median prompt
// tokens of the first and last tenth of its finished, error-free calls.
type PromptGrowth struct {
	PID         string  `json:"pid"`
	Agent       string  `json:"agent"`
	Calls       int     `json:"calls"`
	FirstDecile float64 `json:"first_decile_median"`
	LastDecile  float64 `json:"last_decile_median"`
	Ratio       float64 `json:"ratio"`
}

// minFitCalls is the fewest calls a fit is made from.
const minFitCalls = 8

type tokenCall struct {
	pid                        string
	start                      time.Time
	seconds                    float64
	prompt, cached, completion int
	failed, inFlight           bool
	// firstToken is the seconds to the first token, or -1 for none.
	firstToken float64
	// reasoning is the server's reasoning count, or -1 for none;
	// reasoningChars and replyChars are the lengths of the reasoning text
	// and of the reply, where the call kept its reasoning text.
	reasoning                  int
	reasoningChars, replyChars int
	// cacheClass is what came before the call (cacheClasses), or "" where
	// the round cannot tell.
	cacheClass string
	// setting is the call's reasoning setting ("off", "budget N"), or ""
	// for none.
	setting string
}

func (r *Round) tokenCalls() []tokenCall {
	var out []tokenCall
	for _, pid := range r.Order {
		var previousEnd time.Time
		for _, a := range r.Processes[pid].Activities {
			if a.Class != ModelCall {
				continue
			}
			class := ""
			if r.cacheMarks != nil {
				class = r.cacheClass(pid, previousEnd, a.Start)
			}
			previousEnd = a.End
			c := tokenCall{pid: pid, start: a.Start, seconds: a.End.Sub(a.Start).Seconds(),
				prompt: intArg(a.Args, "prompt_tokens"), cached: intArg(a.Args, "cached_tokens"), completion: intArg(a.Args, "completion_tokens"),
				failed: a.Args["error"] == true, inFlight: a.Args["in_flight"] == true, firstToken: -1, reasoning: -1,
				reasoningChars: intArg(a.Args, "reasoning_chars"), replyChars: intArg(a.Args, "reply_chars")}
			if _, ok := a.Args["reasoning_tokens"]; ok {
				c.reasoning = intArg(a.Args, "reasoning_tokens")
			}
			c.cacheClass = class
			c.setting, _ = a.Args["reasoning_setting"].(string)
			if ms, ok := a.Args["first_token_ms"].(int64); ok {
				c.firstToken = float64(ms) / 1000
			}
			out = append(out, c)
		}
	}
	return out
}

// TokenSplit is nil for a round with no model calls (an artifact-only one).
func (r *Round) TokenSplit() *TokenSplit {
	calls := r.tokenCalls()
	if len(calls) == 0 {
		return nil
	}
	t := &TokenSplit{Estimate: "estimate: an ordinary least-squares fit of each finished, error-free call's wall time on its uncached prompt and completion tokens; the backend reports no prefill/decode times, so the split is a model of the calls, not a measurement"}
	t.Round = tokenStats(calls)
	if t.Round.FirstToken != nil {
		t.Estimate = "estimate: an ordinary least-squares fit of each finished, error-free call's wall time on its uncached prompt and completion tokens, a model of the calls; the first-token split, from streamed calls' recorded first token, is measured"
	}
	agentOf := func(pid string) string {
		p := r.Processes[pid]
		if p.AgentID != "" {
			return p.AgentID
		}
		return p.Role
	}
	byAgent := map[string][]tokenCall{}
	var agents []string
	for _, c := range calls {
		// Calls are grouped by agent and reasoning setting; an agent's calls
		// without a setting keep its plain name.
		a := agentOf(c.pid)
		if c.setting != "" {
			a += " (thinking " + c.setting + ")"
		}
		if _, ok := byAgent[a]; !ok {
			agents = append(agents, a)
		}
		byAgent[a] = append(byAgent[a], c)
	}
	for _, a := range agents {
		s := tokenStats(byAgent[a])
		s.Agent = a
		t.ByAgent = append(t.ByAgent, s)
	}
	byPID := map[string][]tokenCall{}
	for _, c := range calls {
		// A failed or unfinished call reports no tokens.
		if !c.inFlight && !c.failed {
			byPID[c.pid] = append(byPID[c.pid], c)
		}
	}
	for _, pid := range r.Order {
		list := byPID[pid]
		if len(list) == 0 {
			continue
		}
		sort.SliceStable(list, func(i, j int) bool { return list[i].start.Before(list[j].start) })
		k := len(list) / 10
		if k < 1 {
			k = 1
		}
		prompts := func(part []tokenCall) float64 {
			var v []float64
			for _, c := range part {
				v = append(v, float64(c.prompt))
			}
			sort.Float64s(v)
			return median(v)
		}
		g := PromptGrowth{PID: pid, Agent: agentOf(pid), Calls: len(list), FirstDecile: prompts(list[:k]), LastDecile: prompts(list[len(list)-k:])}
		g.Ratio = ratio(g.LastDecile, g.FirstDecile)
		t.Growth = append(t.Growth, g)
	}
	return t
}

func tokenStats(calls []tokenCall) TokenStats {
	s := TokenStats{Calls: len(calls)}
	seen := map[string]bool{}
	var seconds []float64
	var fitCalls []tokenCall
	for _, c := range calls {
		if !seen[c.pid] {
			seen[c.pid] = true
			s.PIDs = append(s.PIDs, c.pid)
		}
		s.TotalS += c.seconds
		seconds = append(seconds, c.seconds)
		s.PromptTokens += c.prompt
		s.CachedTokens += c.cached
		s.CompletionTokens += c.completion
		if !c.failed && !c.inFlight {
			fitCalls = append(fitCalls, c)
		}
	}
	sort.Float64s(seconds)
	s.TotalS, s.MedianS = round3(s.TotalS), round3(median(seconds))
	s.CacheHitRate = ratio(float64(s.CachedTokens), float64(s.PromptTokens))
	s.Fit, s.NoFit = fitLatency(fitCalls)
	s.FirstToken = firstTokenSplit(fitCalls)
	s.Reasoning = reasoningSplit(fitCalls, s.Fit)
	s.CacheByClass = cacheByClass(calls)
	return s
}

func firstTokenSplit(calls []tokenCall) *FirstTokenSplit {
	f := &FirstTokenSplit{}
	var firsts []float64
	for _, c := range calls {
		if c.firstToken < 0 {
			continue
		}
		before := math.Min(c.firstToken, c.seconds)
		f.N++
		f.TotalS += c.seconds
		f.BeforeS += before
		firsts = append(firsts, before)
	}
	if f.N == 0 {
		return nil
	}
	sort.Float64s(firsts)
	f.AfterS = round3(f.TotalS - f.BeforeS)
	f.Share = round3(ratio(f.BeforeS, f.TotalS))
	f.TotalS, f.BeforeS, f.MedianS = round3(f.TotalS), round3(f.BeforeS), round3(median(firsts))
	return f
}

// fitLatency solves the normal equations of y = a + b·u + c·d, with tokens
// in thousands for conditioning.
func fitLatency(calls []tokenCall) (*Fit, string) {
	if len(calls) < minFitCalls {
		return nil, fmt.Sprintf("%d finished calls; a fit needs %d", len(calls), minFitCalls)
	}
	var m [3][4]float64
	var sumY, sumU, sumD float64
	for _, c := range calls {
		row := [3]float64{1, float64(c.prompt-c.cached) / 1000, float64(c.completion) / 1000}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				m[i][j] += row[i] * row[j]
			}
			m[i][3] += row[i] * c.seconds
		}
		sumY += c.seconds
		sumU += row[1]
		sumD += row[2]
	}
	coef, ok := solve3(m)
	if !ok {
		return nil, "the calls' token counts do not vary independently, so the terms cannot be told apart"
	}
	n := float64(len(calls))
	mean := sumY / n
	var ssRes, ssTot float64
	for _, c := range calls {
		pred := coef[0] + coef[1]*float64(c.prompt-c.cached)/1000 + coef[2]*float64(c.completion)/1000
		ssRes += (c.seconds - pred) * (c.seconds - pred)
		ssTot += (c.seconds - mean) * (c.seconds - mean)
	}
	f := &Fit{N: len(calls), A: round6(coef[0]), B: coef[1] / 1000, C: coef[2] / 1000}
	if ssTot > 0 {
		f.R2 = round3(1 - ssRes/ssTot)
	}
	if sumY > 0 {
		f.FixedShare = round3(coef[0] * n / sumY)
		f.PrefillShare = round3(coef[1] * sumU / sumY)
		f.DecodeShare = round3(coef[2] * sumD / sumY)
	}
	f.B, f.C = round9(f.B), round9(f.C)
	if coef[0] < 0 || coef[1] < 0 || coef[2] < 0 {
		f.Caveat = "a negative coefficient: the calls do not follow this model, so the split is not meaningful"
	}
	return f, ""
}

// solve3 solves a 3×3 system given as an augmented matrix, by Gaussian
// elimination with partial pivoting; ok is false for a (near-)singular one.
func solve3(m [3][4]float64) ([3]float64, bool) {
	scale := 0.0
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			scale = math.Max(scale, math.Abs(m[i][j]))
		}
	}
	if scale == 0 {
		return [3]float64{}, false
	}
	for col := 0; col < 3; col++ {
		pivot := col
		for row := col + 1; row < 3; row++ {
			if math.Abs(m[row][col]) > math.Abs(m[pivot][col]) {
				pivot = row
			}
		}
		if math.Abs(m[pivot][col]) < 1e-9*scale {
			return [3]float64{}, false
		}
		m[col], m[pivot] = m[pivot], m[col]
		for row := 0; row < 3; row++ {
			if row == col {
				continue
			}
			k := m[row][col] / m[col][col]
			for j := col; j < 4; j++ {
				m[row][j] -= k * m[col][j]
			}
		}
	}
	return [3]float64{m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]}, true
}

func median(sorted []float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2
}

func round6(v float64) float64 { return math.Round(v*1e6) / 1e6 }
func round9(v float64) float64 { return math.Round(v*1e9) / 1e9 }

// writeText prints the split for people.
func (t *TokenSplit) writeText(b *strings.Builder) {
	fmt.Fprintf(b, "\nmodel time by tokens (%s)\n", t.Estimate)
	rows := append([]TokenStats{t.Round}, t.ByAgent...)
	fmt.Fprintf(b, "  %-14s %6s %8s %7s %10s %10s %5s %10s %8s %11s %9s %5s %18s\n",
		"", "calls", "total", "median", "prompt", "cached", "hit", "completion", "a", "b ms/1k", "c ms/tok", "R²", "fixed/prefill/dec")
	for i, s := range rows {
		name := s.Agent
		if i == 0 {
			name = "round"
		}
		fmt.Fprintf(b, "  %-14s %6d %8s %7s %10d %10d %4.0f%% %10d", name, s.Calls, dur(s.TotalS), dur(s.MedianS), s.PromptTokens, s.CachedTokens, 100*s.CacheHitRate, s.CompletionTokens)
		if f := s.Fit; f != nil {
			fmt.Fprintf(b, " %7.2fs %11.1f %9.1f %5.2f %5.0f/%3.0f/%3.0f%%", f.A, f.B*1e6, f.C*1e3, f.R2, 100*f.FixedShare, 100*f.PrefillShare, 100*f.DecodeShare)
			if f.Caveat != "" {
				fmt.Fprintf(b, "  (%s)", f.Caveat)
			}
		} else {
			fmt.Fprintf(b, "  no fit: %s", s.NoFit)
		}
		fmt.Fprintln(b)
	}
	var measured []string
	for i, s := range rows {
		if f := s.FirstToken; f != nil {
			name := s.Agent
			if i == 0 {
				name = "round"
			}
			measured = append(measured, fmt.Sprintf("%s %.0f%% of %s before it (n=%d, median %s)", name, 100*f.Share, dur(f.TotalS), f.N, dur(f.MedianS)))
		}
	}
	if len(measured) > 0 {
		fmt.Fprintf(b, "  measured first token (queue+prefill before it, decode after): %s\n", strings.Join(measured, "; "))
	}
	var reasoning []string
	for i, s := range rows {
		if r := s.Reasoning; r != nil {
			name := s.Agent
			if i == 0 {
				name = "round"
			}
			line := fmt.Sprintf("%s %.0f%% of %d (n=%d: %d counted, %d estimated)", name, 100*r.Share, r.CompletionTokens, r.Calls, r.Counted, r.Estimated)
			if r.ReasoningS > 0 {
				line += fmt.Sprintf(", ~%s of decode", dur(r.ReasoningS))
			}
			reasoning = append(reasoning, line)
		}
	}
	var classes []string
	for i, s := range rows {
		if len(s.CacheByClass) > 0 {
			name := s.Agent
			if i == 0 {
				name = "round"
			}
			classes = append(classes, name+": "+writeCacheClasses(s.CacheByClass))
		}
	}
	if len(classes) > 0 {
		fmt.Fprintf(b, "  cache hit by what came before the call in its process (since its previous call): %s\n", strings.Join(classes, "; "))
	}
	if len(reasoning) > 0 {
		fmt.Fprintf(b, "  reasoning in completion (counted by the server, or estimated by its share of characters): %s\n", strings.Join(reasoning, "; "))
	}
	if len(t.Growth) > 0 {
		var runs []string
		for _, g := range t.Growth {
			runs = append(runs, fmt.Sprintf("%s %s %.0f→%.0f (%.1f×)", g.Agent, g.PID, g.FirstDecile, g.LastDecile, g.Ratio))
		}
		fmt.Fprintf(b, "  prompt growth (median prompt tokens, first vs last tenth of a run's calls): %s\n", strings.Join(runs, "; "))
	}
}
