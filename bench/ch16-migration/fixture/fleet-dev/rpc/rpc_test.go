package rpc_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"fleetdev.example/dev/rpc"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestCallRetriesTemporaryFailures(t *testing.T) {
	r := rpctest.New()
	r.Fail["m"] = 2
	if _, err := rpc.Call(context.Background(), r, "m", rpc.Request{}, rpc.Options{Timeout: time.Second, Retries: 2}); err != nil {
		t.Fatal(err)
	}
	if n := len(r.Calls("m")); n != 3 {
		t.Fatalf("%d attempts", n)
	}
}

func TestCallZeroTimeoutIsNoDeadline(t *testing.T) {
	r := rpctest.New()
	rpc.Call(context.Background(), r, "m", rpc.Request{}, rpc.Options{})
	if w, _ := r.Last("m"); w.Timeout != 0 {
		t.Fatalf("timeout %v", w.Timeout)
	}
}

func TestCallNegativeRetries(t *testing.T) {
	_, err := rpc.Call(context.Background(), rpctest.New(), "m", rpc.Request{}, rpc.Options{Retries: -1})
	if !errors.Is(err, rpc.ErrBadOptions) {
		t.Fatal(err)
	}
}

func TestDeprecatedHelpers(t *testing.T) {
	r := rpctest.New()
	rpc.CallTimeout(context.Background(), r, "a", rpc.Request{}, 0)
	if w, _ := r.Last("a"); w.Timeout != rpc.DefaultTimeout {
		t.Fatalf("CallTimeout(0) timeout %v", w.Timeout)
	}
	r.Fail["b"] = 5
	rpc.CallRetry(context.Background(), r, "b", rpc.Request{}, 2, 3)
	calls := r.Calls("b")
	if len(calls) != 3 || calls[0].Timeout != 2*time.Second {
		t.Fatalf("CallRetry(2, 3): %+v", calls)
	}
	r.Fail["c"] = 5
	rpc.CallRetry(context.Background(), r, "c", rpc.Request{}, 1, 0)
	if n := len(r.Calls("c")); n != 1 {
		t.Fatalf("CallRetry(attempts 0): %d attempts", n)
	}
}
