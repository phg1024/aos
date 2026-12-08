package reports

import (
	"context"
	"testing"
	"time"

	"fleetdev.example/dev/config"
	"fleetdev.example/dev/rpc"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestHiddenDailyUnsetIsTheDefault(t *testing.T) {
	r := rpctest.New()
	New(r, config.Settings{}).Daily(context.Background())
	if w, _ := r.Last("reports.Daily"); w.Timeout != rpc.DefaultTimeout {
		t.Fatal(w.Timeout)
	}
}

func TestHiddenDailyKeepsWholeSeconds(t *testing.T) {
	for ms, want := range map[int]time.Duration{800: rpc.DefaultTimeout, 2500: 2 * time.Second} {
		r := rpctest.New()
		New(r, config.Settings{ReportsTimeoutMS: ms}).Daily(context.Background())
		if w, _ := r.Last("reports.Daily"); w.Timeout != want {
			t.Errorf("%d: %v", ms, w.Timeout)
		}
	}
}

func TestHiddenWeeklyUnsetAttempts(t *testing.T) {
	r := rpctest.New()
	r.Fail["reports.Weekly"] = 10
	New(r, config.Settings{}).Weekly(context.Background())
	if n := len(r.Calls("reports.Weekly")); n != 1 {
		t.Fatal(n)
	}
}
