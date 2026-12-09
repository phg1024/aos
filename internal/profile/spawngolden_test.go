package profile_test

import (
	"bytes"
	"encoding/json"
	"flag"
	"os"
	"path/filepath"
	"testing"

	"aos/internal/profile/profiletest"
)

var updateSpawnGolden = flag.Bool("update-spawn-golden", false, "rewrite testdata/spawn-golden from this build")

// awaitBoth: two async workers, one await_agents for both.
func awaitBoth() *profiletest.Builder {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0)
	b.Model("pid-000002", 0, 1, 100, 10)
	b.Spawn("pid-000003", "pid-000002", "worker", 1.01)
	b.Model("pid-000003", 1.1, 20, 100, 10)
	b.Exit("pid-000003", 21, 0)
	b.SpawnAgent("pid-000002", "pid-000003", "worker", 1, 1.5, 1.499, true, true)
	b.Spawn("pid-000004", "pid-000002", "worker", 1.51)
	b.Model("pid-000004", 1.6, 30, 100, 10)
	b.Exit("pid-000004", 31, 0)
	b.SpawnAgent("pid-000002", "pid-000004", "worker", 1.5, 2, 1.999, true, true)
	b.Tool("pid-000002", "await_agents pids=pid-000003,pid-000004", 2, 31.5)
	b.Model("pid-000002", 31.5, 32.5, 100, 10)
	b.Exit("pid-000002", 33, 0)
	b.Exit("pid-000001", 34, 0)
	return b
}

// byOrder: two calls whose children are recorded only after each call
// returned and no result names them, so both pair by agent name and order.
func byOrder() *profiletest.Builder {
	b := profiletest.New()
	b.Spawn("pid-000001", "", "", 0)
	b.Spawn("pid-000002", "pid-000001", "supervisor", 0)
	b.SpawnAgent("pid-000002", "pid-000003", "worker", 1, 2, 0, false, false)
	b.Spawn("pid-000003", "pid-000002", "worker", 2.5)
	b.Model("pid-000003", 3, 20, 100, 10)
	b.Exit("pid-000003", 21, 0)
	b.Tool("pid-000002", "run command=sleep 30", 2.6, 22)
	b.SpawnAgent("pid-000002", "pid-000004", "worker", 22, 23, 0, false, false)
	b.Spawn("pid-000004", "pid-000002", "worker", 23.5)
	b.Model("pid-000004", 24, 40, 100, 10)
	b.Exit("pid-000004", 41, 0)
	b.Tool("pid-000002", "run command=sleep 30", 23.6, 50)
	b.Exit("pid-000002", 51, 0)
	b.Exit("pid-000001", 52, 0)
	return b
}

// Rounds in which every spawn_agent call started a child summarize byte
// for byte as they did before the passes in foldSpawns (testdata from
// e63bbce, the commit before them): JSON and text alike.
func TestSpawnPairingLeavesChildfulRoundsUnchanged(t *testing.T) {
	cases := []struct {
		name    string
		b       *profiletest.Builder
		without []string
	}{
		{"blocking-handler", blockingSpawn(true, true, 1.21), nil},
		{"blocking-result", blockingSpawn(false, true, 1.21), nil},
		{"blocking-record", blockingSpawn(false, false, 1.21), nil},
		{"blocking-artifacts-only", blockingSpawn(true, true, 1.21), []string{"kernel", "trace", "calls"}},
		{"async-joined", asyncSpawn(true), nil},
		{"async-not-joined", asyncSpawn(false), nil},
		{"await-both", awaitBoth(), nil},
		{"by-order", byOrder(), nil},
		{"slot-round", slotRound(), nil},
		{"two-agent", profiletest.TwoAgent(), nil},
		{"sleep-poll", profiletest.SleepPoll(), nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			s := load(t, writeRound(t, c.b, c.without...)).Summarize()
			data, err := json.MarshalIndent(s, "", "  ")
			if err != nil {
				t.Fatal(err)
			}
			var text bytes.Buffer
			if err := s.WriteText(&text); err != nil {
				t.Fatal(err)
			}
			got := append(append(data, "\n---\n"...), text.Bytes()...)
			path := filepath.Join("testdata", "spawn-golden", c.name+".txt")
			if *updateSpawnGolden {
				if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, got, 0o644); err != nil {
					t.Fatal(err)
				}
				return
			}
			want, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("the summary changed:\n%s", got)
			}
		})
	}
}
