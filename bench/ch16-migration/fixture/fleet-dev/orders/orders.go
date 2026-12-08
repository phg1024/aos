// Package orders is the order service client.
package orders

import (
	"context"

	"fleetdev.example/dev/config"
	"fleetdev.example/dev/internal/rpcwrap"
	"fleetdev.example/dev/rpc"
)

// Client talks to the order service.
type Client struct {
	rpc rpc.Client
	cfg config.Settings
}

// New returns a Client.
func New(c rpc.Client, cfg config.Settings) *Client { return &Client{rpc: c, cfg: cfg} }

func req(s string) rpc.Request { return rpc.Request{Body: []byte(s)} }

// Place places an order.
func (c *Client) Place(ctx context.Context, id string) error {
	_, err := rpcwrap.Call(ctx, c.rpc, "orders.Place", req(id), c.cfg.OrdersTimeoutSec, c.cfg.OrdersAttempts)
	return err
}

// Get reads an order.
func (c *Client) Get(ctx context.Context, id string) error {
	_, err := rpc.CallRetry(ctx, c.rpc, "orders.Get", req(id), 2, 3)
	return err
}

// Cancel cancels an order.
func (c *Client) Cancel(ctx context.Context, id string) error {
	_, err := rpc.CallTimeout(ctx, c.rpc, "orders.Cancel", req(id), 5)
	return err
}

// List lists open orders.
func (c *Client) List(ctx context.Context) error {
	_, err := rpc.CallRetry(ctx, c.rpc, "orders.List", rpc.Request{}, 4, 2)
	return err
}

// Archive archives old orders, within the configured deadline.
func (c *Client) Archive(ctx context.Context) error {
	_, err := rpc.CallTimeout(ctx, c.rpc, "orders.Archive", rpc.Request{}, c.cfg.OrdersTimeoutSec)
	return err
}

// Ping checks the service.
func (c *Client) Ping(ctx context.Context) error {
	_, err := rpc.CallTimeout(ctx, c.rpc, "orders.Ping", rpc.Request{}, 1)
	return err
}
