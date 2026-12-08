package orders

import (
	"context"
	"testing"
	"time"

	"fleetdev.example/dev/config"
	"fleetdev.example/dev/rpc/rpctest"
)

func TestCalls(t *testing.T) {
	r := rpctest.New()
	for _, m := range []string{"orders.Place", "orders.Get", "orders.List"} {
		r.Fail[m] = 100
	}
	c := New(r, config.Settings{OrdersTimeoutSec: 6, OrdersAttempts: 2})
	ctx := context.Background()
	c.Place(ctx, "o")
	c.Get(ctx, "o")
	c.Cancel(ctx, "o")
	c.List(ctx)
	c.Archive(ctx)
	c.Ping(ctx)
	for m, w := range map[string]struct {
		timeout time.Duration
		n       int
	}{"orders.Place": {6 * time.Second, 2}, "orders.Get": {2 * time.Second, 3}, "orders.Cancel": {5 * time.Second, 1},
		"orders.List": {4 * time.Second, 2}, "orders.Archive": {6 * time.Second, 1}, "orders.Ping": {time.Second, 1}} {
		if calls := r.Calls(m); len(calls) != w.n || calls[0].Timeout != w.timeout {
			t.Errorf("%s: %+v", m, calls)
		}
	}
}
