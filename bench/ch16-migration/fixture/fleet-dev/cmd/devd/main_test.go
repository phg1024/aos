package main

import (
	"context"
	"testing"
	"time"

	"fleetdev.example/dev/rpc/rpctest"
)

func TestControl(t *testing.T) {
	rec := rpctest.New()
	rec.Fail["control.Register"] = 100
	register(context.Background(), rec)
	heartbeat(context.Background(), rec)
	if calls := rec.Calls("control.Register"); len(calls) != 3 || calls[0].Timeout != 5*time.Second {
		t.Errorf("%+v", calls)
	}
	if w, _ := rec.Last("control.Heartbeat"); w.Timeout != 2*time.Second {
		t.Error(w.Timeout)
	}
}
