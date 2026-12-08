package alerts

import (
	"context"
	"testing"
	"time"

	"fleetdev.example/dev/rpc/rpctest"
)

func TestAlerts(t *testing.T) {
	r := rpctest.New()
	r.Fail["alerts.Escalate"] = 100
	a := New(r, 4*time.Second)
	a.Raise(context.Background(), "x")
	a.Resolve(context.Background(), "1")
	a.Escalate(context.Background(), "1", 2)
	if w, _ := r.Last("alerts.Raise"); w.Timeout != 4*time.Second {
		t.Error(w.Timeout)
	}
	if _, ok := r.Last("alerts.Resolve"); !ok {
		t.Error("resolve")
	}
	if calls := r.Calls("alerts.Escalate"); len(calls) != 2 || calls[0].Timeout != 3*time.Second {
		t.Errorf("%+v", calls)
	}
}
