// Package orders is the order service client.
package orders

import (
	"context"
	"time"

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
	_, err := rpc.Call(ctx, c.rpc, "orders.Get", req(id), rpc.Options{Timeout: 2 * time.Second, Retries: 2})
	return err
}

// Cancel cancels an order.
func (c *Client) Cancel(ctx context.Context, id string) error {
	_, err := rpc.Call(ctx, c.rpc, "orders.Cancel", req(id), rpc.Options{Timeout: 5 * time.Second})
	return err
}

// List lists open orders.
func (c *Client) List(ctx context.Context) error {
	_, err := rpc.Call(ctx, c.rpc, "orders.List", rpc.Request{}, rpc.Options{Timeout: 4 * time.Second, Retries: 1})
	return err
}

// Archive archives old orders, within the configured deadline.
func (c *Client) Archive(ctx context.Context) error {
	timeout := rpc.DefaultTimeout
	if c.cfg.OrdersTimeoutSec > 0 {
		timeout = time.Duration(c.cfg.OrdersTimeoutSec) * time.Second
	}
	_, err := rpc.Call(ctx, c.rpc, "orders.Archive", rpc.Request{}, rpc.Options{Timeout: timeout})
	return err
}

// Ping checks the service.
func (c *Client) Ping(ctx context.Context) error {
	_, err := rpc.Call(ctx, c.rpc, "orders.Ping", rpc.Request{}, rpc.Options{Timeout: time.Second})
	return err
}
