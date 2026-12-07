package profile_test

import (
	"strings"
	"testing"

	"aos/internal/profile"
	"aos/internal/profile/profiletest"
)

// Each call is classed by what came before it in its process since its
// previous call, the first that applies of: a compaction, a delegation's
// result, a large tool result. The hit rate is reported per class.
func TestCacheHitByWhatCameBefore(t *testing.T) {
	r := profiletest.New()
	r.Spawn("pid-000001", "", "lead", 0)
	call := func(at float64, cached int) { r.ModelTokens("pid-000001", at, 1, 1000, cached, 50) }
	call(1, 0)                                             // first call
	r.ToolOutput("pid-000001", "read_file", 2.1, 2.2, 100) // small
	call(3, 900)                                           // other
	r.Event("pid-000001", "memory.compacted", 4.5, nil)
	call(5, 100) // after compaction
	r.Delegate("pid-000001", "helper", 6.1)
	r.Spawn("pid-000002", "pid-000001", "helper", 6.2)
	r.ModelTokens("pid-000002", 6.3, 1, 500, 0, 20) // the helper's first call
	r.Exit("pid-000002", 7.5, 0)
	r.DelegateResult("pid-000001", "pid-000002", 7.6)
	call(8, 300)                                               // after delegate_result
	r.ToolOutput("pid-000001", "read_file", 9.1, 9.2, 20*1024) // large
	call(10, 500)                                              // after large tool result
	r.ToolOutput("pid-000001", "read_file", 11.1, 11.2, 20*1024)
	r.Event("pid-000001", "memory.compacted", 11.5, nil)
	call(12, 200) // compaction first
	r.SpawnAgent("pid-000001", "pid-000003", "helper", 13.1, 14, 0, false, true)
	call(15, 700)                             // after spawn_agent's result
	r.ModelError("pid-000001", 16.1, 16.5, 0) // left out
	r.Exit("pid-000001", 17, 0)

	split := load(t, writeRound(t, r)).Summarize().ModelTokens
	if split == nil {
		t.Fatal("no token split")
	}
	got := map[string]profile.CacheClass{}
	var order []string
	for _, k := range split.ByAgent[0].CacheByClass {
		got[k.Class] = k
		order = append(order, k.Class)
	}
	if strings.Join(order, ",") != "first call,after compaction,after delegate_result,after large tool result,other" {
		t.Fatalf("classes %v", order)
	}
	for class, want := range map[string][3]int{
		profile.CacheFirstCall:   {1, 1000, 0},
		profile.CacheOther:       {1, 1000, 900},
		profile.CacheCompaction:  {2, 2000, 300},
		profile.CacheDelegation:  {2, 2000, 1000},
		profile.CacheLargeResult: {1, 1000, 500},
	} {
		k := got[class]
		if k.Calls != want[0] || k.PromptTokens != want[1] || k.CachedTokens != want[2] {
			t.Errorf("%s: %+v, want calls %d, prompt %d, cached %d", class, k, want[0], want[1], want[2])
		}
	}
	if got[profile.CacheCompaction].HitRate != 0.15 {
		t.Errorf("compaction hit rate %.3f", got[profile.CacheCompaction].HitRate)
	}
	round := map[string]int{}
	for _, k := range split.Round.CacheByClass {
		round[k.Class] = k.Calls
	}
	if round[profile.CacheFirstCall] != 2 {
		t.Errorf("the round counts both processes' first calls: %v", round)
	}
	var out strings.Builder
	load(t, writeRound(t, r)).Summarize().WriteText(&out)
	if !strings.Contains(out.String(), "cache hit by what came before the call in its process (since its previous call): round: first call 0% (2 calls), after compaction 15% (2 calls)") {
		t.Errorf("text:\n%s", out.String())
	}
}

// Calls with nothing before them but small results are first calls or other.
func TestCacheClassesWithNothingBefore(t *testing.T) {
	split := load(t, writeRound(t, tokenRound(1.5, 0.0004, 0.02))).Summarize().ModelTokens
	var classes []string
	for _, k := range split.Round.CacheByClass {
		classes = append(classes, k.Class)
	}
	if strings.Join(classes, ",") != "first call,other" {
		t.Fatalf("classes %v", classes)
	}
}
