package shipping

import (
	"context"
	"errors"
	"testing"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/rpc"
	"fleet.example/fleet/rpc/rpctest"
)

func TestHiddenUnsetSettingsKeepTheDefaults(t *testing.T) {
	r := rpctest.New()
	for _, m := range []string{"shipping.Quote", "shipping.Book", "shipping.Cancel", "shipping.Label", "shipping.Rates", "shipping.Manifest", "shipping.Customs"} {
		r.Fail[m] = 100
	}
	c := New(r, config.Default(), nil)
	ctx := context.Background()
	p := Parcel{Order: "o", Warehouse: "w", Country: "FR"}
	c.Quote(ctx, p)
	c.Book(ctx, p, "w")
	c.Cancel(ctx, "o")
	c.Label(ctx, "o")
	c.Rates(ctx)
	if err := c.Manifest(ctx, "d", nil); errors.Is(err, rpc.ErrBadOptions) {
		t.Errorf("manifest: %v", err)
	}
	c.Customs(ctx, p)
	d := rpc.DefaultTimeout
	for method, want := range map[string]struct {
		timeout  time.Duration
		attempts int
	}{
		"shipping.Quote": {d, 1}, "shipping.Book": {d, 1}, "shipping.Cancel": {d, 1}, "shipping.Label": {d, 1},
		"shipping.Rates": {d, 1}, "shipping.Manifest": {30 * time.Second, 1}, "shipping.Customs": {5 * time.Second, 1},
	} {
		calls := r.Calls(method)
		if len(calls) != want.attempts || (len(calls) > 0 && calls[0].Timeout != want.timeout) {
			t.Errorf("%s: %+v, want %d at %v", method, calls, want.attempts, want.timeout)
		}
	}
}

func TestHiddenPickupBudget(t *testing.T) {
	r := rpctest.New()
	budget, _ := New(r, config.Default(), nil).Pickup(context.Background(), "w", 0)
	if budget != 10*time.Second || len(r.Calls("shipping.Pickup")) != 1 {
		t.Fatal(budget, r.Calls("shipping.Pickup"))
	}
}
