package reports

import (
	"context"
	"testing"
	"time"

	"fleetdev.example/dev/config"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestReports(t *testing.T) {
	r := rpctest.New()
	for _, m := range []string{"reports.Weekly", "reports.Orders", "reports.Export"} {
		r.Fail[m] = 100
	}
	b := New(r, config.Settings{ReportsTimeoutMS: 9000, OrdersAttempts: 2})
	ctx := context.Background()
	b.Daily(ctx)
	b.Weekly(ctx)
	b.Orders(ctx)
	b.Export(ctx, "x")
	for m, w := range map[string]struct {
		timeout time.Duration
		n       int
	}{"reports.Daily": {9 * time.Second, 1}, "reports.Weekly": {20 * time.Second, 3}, "reports.Orders": {15 * time.Second, 2}, "reports.Export": {30 * time.Second, 2}} {
		if calls := r.Calls(m); len(calls) != w.n || calls[0].Timeout != w.timeout {
			t.Errorf("%s: %+v", m, calls)
		}
	}
}
