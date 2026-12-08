package orders

import (
	"context"
	"testing"

	"fleetdev.example/dev/config"
	"fleetdev.example/dev/rpc"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestHiddenArchiveUnsetIsTheDefault(t *testing.T) {
	r := rpctest.New()
	New(r, config.Settings{}).Archive(context.Background())
	if w, _ := r.Last("orders.Archive"); w.Timeout != rpc.DefaultTimeout {
		t.Fatal(w.Timeout)
	}
}

func TestHiddenPlaceUnsetIsOneTryAtTheDefault(t *testing.T) {
	r := rpctest.New()
	r.Fail["orders.Place"] = 10
	New(r, config.Settings{}).Place(context.Background(), "o")
	if calls := r.Calls("orders.Place"); len(calls) != 1 || calls[0].Timeout != rpc.DefaultTimeout {
		t.Fatalf("%+v", calls)
	}
}
