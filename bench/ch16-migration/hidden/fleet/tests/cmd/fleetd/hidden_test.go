package main

import (
	"context"
	"testing"

	"fleet.example/fleet/rpc/rpctest"
)

func TestHiddenHeartbeatDoesNotRetry(t *testing.T) {
	r := rpctest.New()
	r.Fail["control.Heartbeat"] = 5
	(&node{id: "n", cp: r}).heartbeat(context.Background())
	if n := len(r.Calls("control.Heartbeat")); n != 1 {
		t.Fatal(n)
	}
}
