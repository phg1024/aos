package callutil

import (
	"context"
	"testing"
	"time"

	"fleet.example/fleet/rpc"
	"fleet.example/fleet/rpc/rpctest"
)

func TestDoSetsDeadlineAndAttempts(t *testing.T) {
	r := rpctest.New()
	r.Fail["m"] = 10
	Do(context.Background(), r, "m", rpc.Request{}, 4, 3)
	calls := r.Calls("m")
	if len(calls) != 3 || calls[0].Timeout != 4*time.Second {
		t.Fatalf("%+v", calls)
	}
}

func TestStatus(t *testing.T) {
	if Status(rpc.Response{Status: 201}, nil) != 201 || Status(rpc.Response{Status: 201}, rpc.ErrTemporary) != 0 {
		t.Fatal("status")
	}
}
