package shipping

import (
	"context"
	"testing"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/inventory"
	"fleet.example/fleet/rpc/rpctest"
)

func settings() config.Settings {
	s := config.Default()
	s.ShippingTimeoutSec, s.ShippingAttempts = 6, 2
	return s
}

func TestConfiguredCalls(t *testing.T) {
	r := rpctest.New()
	for _, m := range []string{"shipping.Quote", "shipping.Book", "shipping.Cancel", "shipping.Rates", "shipping.Manifest", "shipping.Customs"} {
		r.Fail[m] = 100
	}
	c := New(r, settings(), nil)
	ctx := context.Background()
	p := Parcel{Order: "o-1", Warehouse: "w1", WeightKG: 1.2, Country: "DE"}
	c.Quote(ctx, p)
	c.Book(ctx, p, "w1")
	c.Cancel(ctx, "o-1")
	c.Rates(ctx)
	c.Manifest(ctx, "2026-12-08", []string{"o-1"})
	c.Customs(ctx, p)
	for method, want := range map[string]struct {
		timeout  time.Duration
		attempts int
	}{
		"shipping.Quote":    {6 * time.Second, 2},
		"shipping.Book":     {6 * time.Second, 2},
		"shipping.Cancel":   {6 * time.Second, 2},
		"shipping.Rates":    {6 * time.Second, 3},
		"shipping.Manifest": {30 * time.Second, 2},
		"shipping.Customs":  {11 * time.Second, 1},
	} {
		calls := r.Calls(method)
		if len(calls) != want.attempts || calls[0].Timeout != want.timeout {
			t.Errorf("%s: %d attempts at %v, want %d at %v", method, len(calls), calls[0].Timeout, want.attempts, want.timeout)
		}
	}
}

func TestTracking(t *testing.T) {
	r := rpctest.New()
	r.Reply["shipping.Track"] = []byte("in transit")
	c := New(r, settings(), nil)
	if s, err := c.Track(context.Background(), "o-1"); err != nil || s != "in transit" {
		t.Fatal(s, err)
	}
	got := c.TrackMany(context.Background(), []string{"o-1", "o-2"})
	if len(got) != 2 {
		t.Fatal(got)
	}
	for _, w := range r.Calls("shipping.Track")[1:] {
		if w.Timeout != 2*time.Second {
			t.Fatal(w.Timeout)
		}
	}
	if first := r.Calls("shipping.Track")[0]; first.Timeout != 5*time.Second {
		t.Fatal(first.Timeout)
	}
}

func TestTrackDoesNotRetry(t *testing.T) {
	r := rpctest.New()
	r.Fail["shipping.Track"] = 5
	New(r, settings(), nil).Track(context.Background(), "o-1")
	if n := len(r.Calls("shipping.Track")); n != 1 {
		t.Fatal(n)
	}
}

func TestPickup(t *testing.T) {
	r := rpctest.New()
	r.Fail["shipping.Pickup"] = 2
	budget, err := New(r, settings(), nil).Pickup(context.Background(), "w1", 3)
	if err != nil {
		t.Fatal(err)
	}
	calls := r.Calls("shipping.Pickup")
	if len(calls) != 3 || calls[0].Timeout != 10*time.Second {
		t.Fatalf("%+v", calls)
	}
	if budget != 30*time.Second+100*time.Millisecond+200*time.Millisecond {
		t.Fatal(budget)
	}
}

func TestBookMovesStockToTheHub(t *testing.T) {
	r := rpctest.New()
	c := New(r, settings(), inventory.New(r))
	c.Book(context.Background(), Parcel{Order: "o-1", Warehouse: "w1"}, "hub")
	if _, ok := r.Last("inventory.Transfer"); !ok {
		t.Fatal("no transfer")
	}
}

func TestZonesAndLabel(t *testing.T) {
	r := rpctest.New()
	r.Reply["shipping.Zones"] = []byte(`["EU","US"]`)
	c := New(r, settings(), nil)
	zones, err := c.Zones(context.Background())
	if err != nil || len(zones) != 2 {
		t.Fatal(zones, err)
	}
	c.Label(context.Background(), "o-1")
	if w, _ := r.Last("shipping.Zones"); w.Timeout != 3*time.Second {
		t.Fatal(w.Timeout)
	}
	if w, _ := r.Last("shipping.Label"); w.Timeout != 6*time.Second {
		t.Fatal(w.Timeout)
	}
}
