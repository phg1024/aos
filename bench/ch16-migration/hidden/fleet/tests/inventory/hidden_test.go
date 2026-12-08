package inventory

import (
	"context"
	"testing"
	"time"

	"fleet.example/fleet/rpc/rpctest"
)

func TestHiddenReleaseRetriesThenSucceeds(t *testing.T) {
	r := rpctest.New()
	r.Fail["inventory.Release"] = 3
	if err := New(r).Release(context.Background(), "o"); err != nil {
		t.Fatal(err)
	}
	if calls := r.Calls("inventory.Release"); len(calls) != 4 || calls[3].Attempt != 4 || calls[3].Timeout != 5*time.Second {
		t.Fatalf("%+v", calls)
	}
}
