package billing

import (
	"bytes"
	"context"
	"errors"
	"os"
	"testing"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/inventory"
	"fleet.example/fleet/rpc/rpctest"
)

func settings() config.Settings {
	s := config.Default()
	s.BillingTimeoutSec, s.BillingAttempts = 7, 3
	return s
}

func TestConfiguredCalls(t *testing.T) {
	r := rpctest.New()
	for _, m := range []string{"billing.Charge", "billing.Refund", "billing.Invoice", "billing.History", "billing.Authorize", "billing.Dispute"} {
		r.Fail[m] = 100
	}
	c := New(r, settings(), nil)
	ctx := context.Background()
	c.Charge(ctx, Charge{Order: "o-1", Customer: "c-1", Cents: 1299, Currency: "USD"})
	c.Refund(ctx, "o-1", 100)
	c.Invoice(ctx, "o-1")
	c.History(ctx, "c-1")
	c.Authorize(ctx, Charge{Order: "o-2", Cents: 5})
	c.Dispute(ctx, "o-1", "not received")
	for method, want := range map[string]struct {
		timeout  time.Duration
		attempts int
	}{
		"billing.Charge":    {7 * time.Second, 3},
		"billing.Refund":    {7 * time.Second, 3},
		"billing.Invoice":   {7 * time.Second, 3},
		"billing.History":   {7 * time.Second, 3},
		"billing.Authorize": {10 * time.Second, 3},
		"billing.Dispute":   {14 * time.Second, 2},
	} {
		calls := r.Calls(method)
		if len(calls) != want.attempts || calls[0].Timeout != want.timeout {
			t.Errorf("%s: %d attempts at %v, want %d at %v", method, len(calls), calls[0].Timeout, want.attempts, want.timeout)
		}
	}
}

func TestFixedCalls(t *testing.T) {
	r := rpctest.New()
	r.Fail["billing.Rates"] = 100
	c := New(r, settings(), nil)
	ctx := context.Background()
	c.Void(ctx, "o-1")
	c.Balance(ctx, "c-1")
	c.Capture(ctx, "o-1")
	c.Statement(ctx, "c-1", "2026-11")
	c.Rates(ctx)
	c.Ping(ctx)
	for method, want := range map[string]time.Duration{
		"billing.Void": 7 * time.Second, "billing.Balance": 7 * time.Second, "billing.Capture": 10 * time.Second,
		"billing.Statement": 30 * time.Second, "billing.Rates": 5 * time.Second, "billing.Ping": time.Second,
	} {
		if w, ok := r.Last(method); !ok || w.Timeout != want {
			t.Errorf("%s: %v, want %v", method, w.Timeout, want)
		}
	}
	if n := len(r.Calls("billing.Rates")); n != 3 {
		t.Errorf("rates: %d attempts", n)
	}
}

func TestDeclinedChargeReleasesStock(t *testing.T) {
	r := rpctest.New()
	r.Reply["billing.Charge"] = nil
	declined := &statusClient{Recorder: r, status: map[string]int{"billing.Charge": 402}}
	c := New(declined, settings(), inventory.New(declined))
	err := c.Charge(context.Background(), Charge{Order: "o-9", Cents: 500})
	if !errors.Is(err, ErrDeclined) {
		t.Fatal(err)
	}
	if _, ok := r.Last("inventory.Release"); !ok {
		t.Fatal("stock not released")
	}
}

func TestChargeRequestMatchesGolden(t *testing.T) {
	r := rpctest.New()
	New(r, settings(), nil).Charge(context.Background(), Charge{Order: "o-1", Customer: "c-1", Cents: 1299, Currency: "USD"})
	want, err := os.ReadFile("../testdata/charge_request.json")
	if err != nil {
		t.Fatal(err)
	}
	w, _ := r.Last("billing.Charge")
	if !bytes.Equal(bytes.TrimSpace(want), w.Body) {
		t.Fatalf("body %s", w.Body)
	}
}
