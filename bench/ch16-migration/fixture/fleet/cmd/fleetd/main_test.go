package main

import (
	"context"
	"testing"
	"time"

	"fleet.example/fleet/rpc/rpctest"
)

func TestStartRegistersAndAnnounces(t *testing.T) {
	r := rpctest.New()
	r.Reply["control.Config"] = []byte(`{"billing.timeout_sec":"9","notify.timeout":"4s"}`)
	n := &node{id: "n1", region: "eu", cp: r}
	cs, err := start(context.Background(), n)
	if err != nil {
		t.Fatal(err)
	}
	if cs.billing == nil || cs.audit == nil {
		t.Fatal("clients not wired")
	}
	n.deregister(context.Background())
	for method, want := range map[string]time.Duration{
		"control.Register": 5 * time.Second, "control.Config": 5 * time.Second, "control.Announce": 3 * time.Second,
		"control.Heartbeat": 2 * time.Second, "control.Deregister": 5 * time.Second,
	} {
		if w, ok := r.Last(method); !ok || w.Timeout != want {
			t.Errorf("%s: %v, want %v", method, w.Timeout, want)
		}
	}
}

func TestRegisterAndConfigRetry(t *testing.T) {
	r := rpctest.New()
	r.Fail["control.Register"] = 100
	r.Fail["control.Config"] = 100
	n := &node{id: "n1", cp: r}
	n.register(context.Background())
	n.fetchConfig(context.Background())
	if a, b := len(r.Calls("control.Register")), len(r.Calls("control.Config")); a != 3 || b != 5 {
		t.Fatal(a, b)
	}
}
