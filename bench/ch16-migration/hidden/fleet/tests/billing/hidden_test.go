package billing

import (
	"context"
	"errors"
	"testing"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/rpc"
	"fleet.example/fleet/rpc/rpctest"
)

type hiddenCall struct {
	timeout  time.Duration
	attempts int
}

func hiddenFailing(methods ...string) *rpctest.Recorder {
	r := rpctest.New()
	for _, m := range methods {
		r.Fail[m] = 100
	}
	return r
}

func hiddenCheck(t *testing.T, r *rpctest.Recorder, want map[string]hiddenCall) {
	t.Helper()
	for method, w := range want {
		calls := r.Calls(method)
		if len(calls) != w.attempts || (len(calls) > 0 && calls[0].Timeout != w.timeout) {
			t.Errorf("%s: %d attempts, want %d at %v; %+v", method, len(calls), w.attempts, w.timeout, calls)
		}
	}
}

// A fresh deployment sets nothing: every call keeps the platform default
// and makes one attempt.
func TestHiddenUnsetSettingsKeepTheDefaults(t *testing.T) {
	methods := []string{"billing.Charge", "billing.Refund", "billing.Invoice", "billing.Void", "billing.Balance", "billing.History", "billing.Authorize", "billing.Dispute"}
	r := hiddenFailing(methods...)
	c := New(r, config.Default(), nil)
	ctx := context.Background()
	c.Charge(ctx, Charge{Order: "o", Cents: 1})
	c.Refund(ctx, "o", 1)
	c.Invoice(ctx, "o")
	c.Void(ctx, "o")
	c.Balance(ctx, "c")
	c.History(ctx, "c")
	if err := c.Authorize(ctx, Charge{Order: "o", Cents: 1}); errors.Is(err, rpc.ErrBadOptions) {
		t.Errorf("authorize: %v", err)
	}
	c.Dispute(ctx, "o", "r")
	d := rpc.DefaultTimeout
	hiddenCheck(t, r, map[string]hiddenCall{
		"billing.Charge": {d, 1}, "billing.Refund": {d, 1}, "billing.Invoice": {d, 1}, "billing.Void": {d, 1},
		"billing.Balance": {d, 1}, "billing.History": {d, 1}, "billing.Authorize": {10 * time.Second, 1}, "billing.Dispute": {d, 2},
	})
}

func TestHiddenOneAttempt(t *testing.T) {
	r := hiddenFailing("billing.History", "billing.Authorize")
	s := config.Default()
	s.BillingTimeoutSec, s.BillingAttempts = 4, 1
	c := New(r, s, nil)
	c.History(context.Background(), "c")
	c.Authorize(context.Background(), Charge{Order: "o", Cents: 1})
	hiddenCheck(t, r, map[string]hiddenCall{"billing.History": {4 * time.Second, 1}, "billing.Authorize": {10 * time.Second, 1}})
}
