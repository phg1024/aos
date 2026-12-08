package rpcwrap

import (
	"context"
	"errors"
	"testing"

	"fleetdev.example/dev/rpc"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestHiddenUnsetSecondsIsTheDefault(t *testing.T) {
	r := rpctest.New()
	Call(context.Background(), r, "m", rpc.Request{}, 0, 1)
	if w, _ := r.Last("m"); w.Timeout != rpc.DefaultTimeout {
		t.Fatal(w.Timeout)
	}
}

func TestHiddenTriesBelowOneIsOnce(t *testing.T) {
	r := rpctest.New()
	r.Fail["m"] = 10
	_, err := Call(context.Background(), r, "m", rpc.Request{}, 3, 0)
	if errors.Is(err, rpc.ErrBadOptions) || len(r.Calls("m")) != 1 {
		t.Fatal(err, r.Calls("m"))
	}
}
