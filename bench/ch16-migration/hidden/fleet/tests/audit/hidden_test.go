package audit

import (
	"context"
	"errors"
	"testing"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/rpc"
	"fleet.example/fleet/rpc/rpctest"
)

func TestHiddenUnsetDeadlineIsTheDefault(t *testing.T) {
	r := rpctest.New()
	r.Fail["audit.Flush"] = 100
	l := New(r, config.Default())
	l.Append(context.Background(), Entry{Actor: "a", Action: "b"})
	l.Flush(context.Background())
	if w, _ := r.Last("audit.Append"); w.Timeout != rpc.DefaultTimeout {
		t.Errorf("append %v", w.Timeout)
	}
	if calls := r.Calls("audit.Flush"); len(calls) != 3 || calls[0].Timeout != rpc.DefaultTimeout {
		t.Errorf("flush %+v", calls)
	}
}

// The setting is milliseconds, and the log has always been given whole
// seconds of it, and the default below one.
func TestHiddenMillisecondsKeepWholeSeconds(t *testing.T) {
	for ms, want := range map[int]time.Duration{800: rpc.DefaultTimeout, 2500: 2 * time.Second, 1000: time.Second} {
		r := rpctest.New()
		s := config.Default()
		s.AuditTimeoutMS = ms
		New(r, s).Append(context.Background(), Entry{Actor: "a", Action: "b"})
		if w, _ := r.Last("audit.Append"); w.Timeout != want {
			t.Errorf("%d ms: %v, want %v", ms, w.Timeout, want)
		}
	}
}

func TestHiddenQueryShortWindow(t *testing.T) {
	for within, want := range map[time.Duration]time.Duration{0: rpc.DefaultTimeout, 1500 * time.Millisecond: time.Second, 200 * time.Millisecond: rpc.DefaultTimeout} {
		r := rpctest.New()
		New(r, config.Default()).Query(context.Background(), "x", within)
		if w, _ := r.Last("audit.Query"); w.Timeout != want {
			t.Errorf("%v: %v, want %v", within, w.Timeout, want)
		}
	}
}

func TestHiddenExportShortBudget(t *testing.T) {
	for budget, want := range map[time.Duration]time.Duration{0: rpc.DefaultTimeout, 500 * time.Millisecond: rpc.DefaultTimeout, 2500 * time.Millisecond: 2 * time.Second} {
		r := rpctest.New()
		New(r, config.Default()).Export(context.Background(), "x", budget)
		if w, _ := r.Last("audit.Export"); w.Timeout != want {
			t.Errorf("%v: %v, want %v", budget, w.Timeout, want)
		}
	}
}

func TestHiddenVerifyAttemptsBelowOneIsOneTry(t *testing.T) {
	for _, attempts := range []int{0, 1} {
		r := rpctest.New()
		r.Fail["audit.Verify"] = 100
		err := New(r, config.Default()).Verify(context.Background(), attempts)
		if errors.Is(err, rpc.ErrBadOptions) || !errors.Is(err, rpc.ErrTemporary) {
			t.Errorf("attempts %d: %v", attempts, err)
		}
		if n := len(r.Calls("audit.Verify")); n != 1 {
			t.Errorf("attempts %d: %d tries", attempts, n)
		}
	}
}
