package profile_test

import (
	"strings"
	"testing"

	"aos/internal/profile"
	"aos/internal/profile/profiletest"
)

// tokenRound is a root agent making twelve calls whose latency follows
// latency = a + b·uncached + c·completion exactly, a failed call, and a
// child agent making three calls that follow the same model.
func tokenRound(a, b, c float64) *profiletest.Builder {
	r := profiletest.New()
	r.Spawn("pid-000001", "", "lead", 0)
	cursor := 0.5
	for i := 0; i < 12; i++ {
		prompt, cached, completion := 4000+1000*i, (i%3)*1000, 50+37*((i*5)%7)
		y := a + b*float64(prompt-cached) + c*float64(completion)
		r.ModelTokens("pid-000001", cursor, y, prompt, cached, completion)
		cursor += y + 0.5
	}
	r.ModelError("pid-000001", cursor, cursor+1, 0)
	cursor += 1.5
	r.Spawn("pid-000002", "pid-000001", "helper", cursor)
	for i := 0; i < 3; i++ {
		prompt, completion := 2000+500*i, 80+10*i
		y := a + b*float64(prompt) + c*float64(completion)
		r.ModelTokens("pid-000002", cursor+0.1, y, prompt, 0, completion)
		cursor += y + 0.2
	}
	r.Exit("pid-000002", cursor, 0)
	r.Exit("pid-000001", cursor+0.5, 0)
	return r
}

func TestTheTokenFitRecoversKnownCoefficients(t *testing.T) {
	const a, b, c = 1.5, 0.0004, 0.02
	r := load(t, writeRound(t, tokenRound(a, b, c)))
	s := r.Summarize()
	split := s.ModelTokens
	if split == nil {
		t.Fatal("no token split")
	}
	if !strings.Contains(split.Estimate, "estimate") {
		t.Errorf("the split is not marked an estimate: %q", split.Estimate)
	}
	if split.Round.Calls != 16 || len(split.ByAgent) != 2 {
		t.Fatalf("round calls %d, agents %d", split.Round.Calls, len(split.ByAgent))
	}
	lead := split.ByAgent[0]
	if lead.Agent != "lead" || lead.Calls != 13 {
		t.Fatalf("first agent %q with %d calls", lead.Agent, lead.Calls)
	}
	var prompt, cached int
	for i := 0; i < 12; i++ {
		prompt += 4000 + 1000*i
		cached += (i % 3) * 1000
	}
	if lead.PromptTokens != prompt || lead.CachedTokens != cached {
		t.Errorf("lead tokens %d/%d, want %d/%d", lead.PromptTokens, lead.CachedTokens, prompt, cached)
	}
	near(t, "hit rate", lead.CacheHitRate, float64(cached)/float64(prompt))
	for _, stats := range []profile.TokenStats{split.Round, lead} {
		f := stats.Fit
		if f == nil {
			t.Fatalf("%s: no fit: %s", stats.Agent, stats.NoFit)
		}
		// The failed call is left out of the fit.
		if want := stats.Calls - 1; f.N != want {
			t.Errorf("%s: fit over %d calls, want %d", stats.Agent, f.N, want)
		}
		near(t, "a", f.A, a)
		near(t, "b per 1k", f.B*1000, b*1000)
		near(t, "c per 1k", f.C*1000, c*1000)
		near(t, "R²", f.R2, 1)
		near(t, "shares", f.FixedShare+f.PrefillShare+f.DecodeShare, 1)
		if f.Caveat != "" {
			t.Errorf("caveat on an exact fit: %s", f.Caveat)
		}
	}
	// The lead's shares, from its calls.
	var sumY, sumU, sumD float64
	for i := 0; i < 12; i++ {
		u, d := float64(4000+1000*i-(i%3)*1000), float64(50+37*((i*5)%7))
		sumY += a + b*u + c*d
		sumU += u
		sumD += d
	}
	near(t, "fixed share", lead.Fit.FixedShare, 12*a/sumY)
	near(t, "prefill share", lead.Fit.PrefillShare, b*sumU/sumY)
	near(t, "decode share", lead.Fit.DecodeShare, c*sumD/sumY)

	helper := split.ByAgent[1]
	if helper.Fit != nil || !strings.Contains(helper.NoFit, "needs 8") {
		t.Errorf("three calls fit: %+v %q", helper.Fit, helper.NoFit)
	}
	if len(split.Growth) != 2 {
		t.Fatalf("growth for %d runs", len(split.Growth))
	}
	// The failed call, which reports no tokens, is not the last tenth.
	g := split.Growth[0]
	if g.PID != "pid-000001" || g.Calls != 12 || g.FirstDecile != 4000 || g.LastDecile != 15000 {
		t.Errorf("lead growth %+v", g)
	}

	var out strings.Builder
	if err := s.WriteText(&out); err != nil {
		t.Fatal(err)
	}
	text := out.String()
	for _, want := range []string{"model time by tokens (estimate:", "no fit: 3 finished calls", "prompt growth", "lead pid-000001"} {
		if !strings.Contains(text, want) {
			t.Errorf("text lacks %q:\n%s", want, text)
		}
	}
}

func TestTokenFitsThatCannotBeMadeOrRead(t *testing.T) {
	// Completion tokens a fixed multiple of uncached prompt tokens: the
	// terms cannot be told apart.
	r := profiletest.New()
	r.Spawn("pid-000001", "", "lead", 0)
	cursor := 0.5
	for i := 0; i < 10; i++ {
		u := 1000 * (i + 1)
		y := 1 + 0.001*float64(u)
		r.ModelTokens("pid-000001", cursor, y, u, 0, u/10)
		cursor += y + 0.5
	}
	r.Exit("pid-000001", cursor, 0)
	split := load(t, writeRound(t, r)).Summarize().ModelTokens
	if split.Round.Fit != nil || !strings.Contains(split.Round.NoFit, "do not vary independently") {
		t.Errorf("collinear calls fit: %+v %q", split.Round.Fit, split.Round.NoFit)
	}

	// Latency falling with prompt tokens: a fit, flagged.
	r = profiletest.New()
	r.Spawn("pid-000001", "", "lead", 0)
	cursor = 0.5
	for i := 0; i < 10; i++ {
		u, d := 1000*(i+1), 20+15*(i%4)
		y := 6 - 0.0002*float64(u) + 0.01*float64(d)
		r.ModelTokens("pid-000001", cursor, y, u, 0, d)
		cursor += y + 0.5
	}
	r.Exit("pid-000001", cursor, 0)
	split = load(t, writeRound(t, r)).Summarize().ModelTokens
	if f := split.Round.Fit; f == nil || f.B >= 0 || f.Caveat == "" {
		t.Errorf("a negative coefficient is not flagged: %+v", f)
	}

	// No model calls: no split.
	r = profiletest.New()
	r.Spawn("pid-000001", "", "lead", 0)
	r.Tool("pid-000001", "read_file path=x", 1, 2)
	r.Exit("pid-000001", 3, 0)
	if split := load(t, writeRound(t, r)).Summarize().ModelTokens; split != nil {
		t.Errorf("a split without calls: %+v", split)
	}
}
