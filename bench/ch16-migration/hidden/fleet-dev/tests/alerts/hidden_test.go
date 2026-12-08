package alerts

import (
	"context"
	"errors"
	"testing"
	"time"

	"fleetdev.example/dev/rpc"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestHiddenRaiseUnsetIsTheDefault(t *testing.T) {
	r := rpctest.New()
	New(r, 0).Raise(context.Background(), "x")
	if w, _ := r.Last("alerts.Raise"); w.Timeout != rpc.DefaultTimeout {
		t.Fatal(w.Timeout)
	}
}

func TestHiddenRaiseKeepsWholeSeconds(t *testing.T) {
	for setting, want := range map[time.Duration]time.Duration{500 * time.Millisecond: rpc.DefaultTimeout, 2500 * time.Millisecond: 2 * time.Second} {
		r := rpctest.New()
		New(r, setting).Raise(context.Background(), "x")
		if w, _ := r.Last("alerts.Raise"); w.Timeout != want {
			t.Errorf("%v: %v", setting, w.Timeout)
		}
	}
}

func TestHiddenResolveUsesTheDefault(t *testing.T) {
	r := rpctest.New()
	New(r, 0).Resolve(context.Background(), "1")
	if w, _ := r.Last("alerts.Resolve"); w.Timeout != rpc.DefaultTimeout {
		t.Fatal(w.Timeout)
	}
}

func TestHiddenEscalateTriesBelowOneIsOnce(t *testing.T) {
	r := rpctest.New()
	r.Fail["alerts.Escalate"] = 10
	err := New(r, 0).Escalate(context.Background(), "1", 0)
	if errors.Is(err, rpc.ErrBadOptions) || len(r.Calls("alerts.Escalate")) != 1 {
		t.Fatal(err)
	}
}
