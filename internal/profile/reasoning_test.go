package profile_test

import (
	"math"
	"strings"
	"testing"

	"aos/internal/profile/profiletest"
)

// Completion splits into reasoning and reply: at the server's count where
// it sent one, else by the share of characters of reasoning kept apart or
// inline in <think>; calls that show neither, and failed calls, are left
// out.
func TestReasoningSplitsCompletion(t *testing.T) {
	const a, b, c = 1.0, 0.0002, 0.016
	r := profiletest.New()
	r.Spawn("pid-000001", "", "lead", 0)
	cursor := 0.5
	call := func(prompt, completion int) {
		y := a + b*float64(prompt) + c*float64(completion)
		r.ModelTokens("pid-000001", cursor, y, prompt, 0, completion)
		cursor += y + 0.5
	}
	for i := 0; i < 8; i++ {
		call(3000+700*i, 100+31*((i*3)%5)) // no reasoning shown
	}
	counted := 120
	call(5000, 200)
	r.Reasoning(&counted, "", "{}") // 120 counted
	call(5200, 300)
	r.Reasoning(nil, strings.Repeat("r", 300), strings.Repeat("v", 100)) // 225 estimated
	call(5400, 100)
	r.Reasoning(nil, "", "<think>"+strings.Repeat("é", 30)+"</think>"+strings.Repeat("v", 70)) // 30 estimated
	zero := 0
	call(5600, 50)
	r.Reasoning(&zero, "ignored when counted", "{}") // 0 counted
	r.ModelError("pid-000001", cursor, cursor+1, 0)
	r.Reasoning(nil, "a failed call", "")
	r.Exit("pid-000001", cursor+2, 0)

	split := load(t, writeRound(t, r)).Summarize().ModelTokens
	if split == nil || split.Round.Reasoning == nil {
		t.Fatal("no reasoning split")
	}
	got := split.Round.Reasoning
	if got.Calls != 4 || got.Counted != 2 || got.Estimated != 2 {
		t.Fatalf("calls %d (counted %d, estimated %d), want 4 (2, 2)", got.Calls, got.Counted, got.Estimated)
	}
	if got.CompletionTokens != 650 || got.ReasoningTokens != 120+225+30 {
		t.Fatalf("reasoning %d of %d, want 375 of 650", got.ReasoningTokens, got.CompletionTokens)
	}
	if math.Abs(got.Share-0.577) > 0.001 {
		t.Errorf("share %.3f", got.Share)
	}
	if split.Round.Fit == nil || math.Abs(got.ReasoningS-c*375) > 0.05 {
		t.Errorf("reasoning decode %.3fs, want about %.3fs from the fit", got.ReasoningS, c*375)
	}
	if lead := split.ByAgent[0]; lead.Reasoning == nil || lead.Reasoning.ReasoningTokens != 375 {
		t.Errorf("the agent row has no reasoning split: %+v", lead.Reasoning)
	}
	var text strings.Builder
	load(t, writeRound(t, r)).Summarize().WriteText(&text)
	if !strings.Contains(text.String(), "reasoning in completion") || !strings.Contains(text.String(), "round 58% of 650 (n=4: 2 counted, 2 estimated)") {
		t.Errorf("text lacks the reasoning line:\n%s", text.String())
	}
}

// A round whose calls show no reasoning has no split.
func TestNoReasoningShownNoSplit(t *testing.T) {
	split := load(t, writeRound(t, tokenRound(1.5, 0.0004, 0.02))).Summarize().ModelTokens
	if split.Round.Reasoning != nil {
		t.Fatalf("a split from calls that show no reasoning: %+v", split.Round.Reasoning)
	}
}

// Calls are grouped by agent and reasoning setting: an agent's calls sent
// with a setting form a row per setting, read from the start lines; its
// calls without one keep the agent's plain name.
func TestTokenSplitGroupsByReasoningSetting(t *testing.T) {
	r := profiletest.New()
	r.Spawn("pid-000001", "", "lead", 0)
	cursor := 0.5
	for i := 0; i < 6; i++ {
		r.ModelTokens("pid-000001", cursor, 2, 3000+100*i, 0, 200)
		cursor += 2.5
		r.ModelTokens("pid-000001", cursor, 1, 3000+100*i, 0, 50)
		r.ReasoningSetting("off")
		cursor += 1.5
		r.ModelTokens("pid-000001", cursor, 1.5, 3000+100*i, 0, 120)
		r.ReasoningSetting("budget 512")
		cursor += 2
	}
	r.Exit("pid-000001", cursor, 0)
	split := load(t, writeRound(t, r)).Summarize().ModelTokens
	if split == nil || len(split.ByAgent) != 3 {
		t.Fatalf("rows = %+v", split)
	}
	for i, want := range []struct {
		agent      string
		completion int
	}{{"lead", 1200}, {"lead (thinking off)", 300}, {"lead (thinking budget 512)", 720}} {
		if row := split.ByAgent[i]; row.Agent != want.agent || row.Calls != 6 || row.CompletionTokens != want.completion {
			t.Fatalf("row %d = %+v", i, row)
		}
	}
	if split.Round.Calls != 18 {
		t.Fatalf("round = %+v", split.Round)
	}
}
