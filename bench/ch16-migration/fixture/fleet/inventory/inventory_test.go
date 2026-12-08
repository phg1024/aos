package inventory

import (
	"context"
	"testing"
	"time"

	"fleet.example/fleet/rpc/rpctest"
)

type want struct {
	method   string
	timeout  time.Duration
	attempts int
}

// Every call keeps its deadline and its number of attempts when the
// service keeps failing.
func TestDeadlinesAndAttempts(t *testing.T) {
	ctx := context.Background()
	r := rpctest.New()
	for _, m := range []string{"inventory.Lookup", "inventory.Reserve", "inventory.Release", "inventory.Restock", "inventory.Transfer", "inventory.Warehouses", "inventory.Adjust", "inventory.Snapshot", "inventory.Ping"} {
		r.Fail[m] = 100
	}
	c := New(r)
	c.Lookup(ctx, "sku-1")
	c.Reserve(ctx, "o-1", "sku-1", "w1", 2)
	c.Release(ctx, "o-1")
	c.Restock(ctx, "sku-1", "w1", 5)
	c.Transfer(ctx, "sku-1", "w1", "w2", 1)
	c.Warehouses(ctx)
	c.Adjust(ctx, Item{SKU: "sku-1", Warehouse: "w1", Quantity: 3}, "count")
	c.Snapshot(ctx, "eod")
	c.Ping(ctx)
	for _, w := range []want{
		{"inventory.Lookup", 2 * time.Second, 3},
		{"inventory.Reserve", 5 * time.Second, 1},
		{"inventory.Release", 5 * time.Second, 4},
		{"inventory.Restock", 10 * time.Second, 1},
		{"inventory.Transfer", 15 * time.Second, 1},
		{"inventory.Warehouses", 3 * time.Second, 2},
		{"inventory.Adjust", 8 * time.Second, 1},
		{"inventory.Snapshot", 60 * time.Second, 2},
		{"inventory.Ping", 1 * time.Second, 1},
	} {
		calls := r.Calls(w.method)
		if len(calls) != w.attempts {
			t.Errorf("%s: %d attempts, want %d", w.method, len(calls), w.attempts)
			continue
		}
		if calls[0].Timeout != w.timeout {
			t.Errorf("%s: timeout %v, want %v", w.method, calls[0].Timeout, w.timeout)
		}
	}
}

func TestCount(t *testing.T) {
	r := rpctest.New()
	r.Reply["inventory.Lookup"] = []byte(`[{"sku":"a","warehouse":"w1","quantity":2},{"sku":"a","warehouse":"w2","quantity":5}]`)
	n, err := New(r).Count(context.Background(), "a")
	if err != nil || n != 7 {
		t.Fatalf("%d %v", n, err)
	}
}

func TestReserveRejectsNonPositive(t *testing.T) {
	r := rpctest.New()
	if err := New(r).Reserve(context.Background(), "o", "a", "w", 0); err == nil {
		t.Fatal("reserved 0")
	}
	if len(r.Sent) != 0 {
		t.Fatal("sent")
	}
}

func TestTransferToSelfSendsNothing(t *testing.T) {
	r := rpctest.New()
	New(r).Transfer(context.Background(), "a", "w1", "w1", 3)
	if len(r.Sent) != 0 {
		t.Fatal("sent")
	}
}
