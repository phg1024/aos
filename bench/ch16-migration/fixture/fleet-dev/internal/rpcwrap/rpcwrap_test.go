package rpcwrap

import (
	"context"
	"testing"
	"time"

	"fleetdev.example/dev/rpc"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestCall(t *testing.T) {
	r := rpctest.New()
	r.Fail["m"] = 10
	Call(context.Background(), r, "m", rpc.Request{}, 3, 2)
	if calls := r.Calls("m"); len(calls) != 2 || calls[0].Timeout != 3*time.Second {
		t.Fatalf("%+v", calls)
	}
}
