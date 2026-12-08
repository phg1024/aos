package callutil

import (
	"context"
	"errors"
	"testing"
	"time"

	"fleet.example/fleet/rpc"
	"fleet.example/fleet/rpc/rpctest"
)

func TestHiddenDoUnsetDeadlineIsTheDefault(t *testing.T) {
	r := rpctest.New()
	r.Fail["a"], r.Fail["b"] = 100, 100
	Do(context.Background(), r, "a", rpc.Request{}, 0, 1)
	Do(context.Background(), r, "b", rpc.Request{}, 0, 3)
	if calls := r.Calls("a"); len(calls) != 1 || calls[0].Timeout != rpc.DefaultTimeout {
		t.Errorf("a: %+v", calls)
	}
	if calls := r.Calls("b"); len(calls) != 3 || calls[0].Timeout != rpc.DefaultTimeout {
		t.Errorf("b: %+v", calls)
	}
}

func TestHiddenDoAttemptsBelowOneIsOneTry(t *testing.T) {
	for _, attempts := range []int{0, 1, -2} {
		r := rpctest.New()
		r.Fail["m"] = 100
		_, err := Do(context.Background(), r, "m", rpc.Request{}, 4, attempts)
		if errors.Is(err, rpc.ErrBadOptions) || !errors.Is(err, rpc.ErrTemporary) {
			t.Errorf("attempts %d: %v", attempts, err)
		}
		if calls := r.Calls("m"); len(calls) != 1 || calls[0].Timeout != 4*time.Second {
			t.Errorf("attempts %d: %+v", attempts, calls)
		}
	}
}
