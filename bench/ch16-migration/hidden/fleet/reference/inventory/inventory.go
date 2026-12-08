// Package inventory is the client for the warehouse inventory service.
package inventory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"fleet.example/fleet/rpc"
)

// Item is one stock line.
type Item struct {
	SKU       string `json:"sku"`
	Warehouse string `json:"warehouse"`
	Quantity  int    `json:"quantity"`
}

// ErrShort is returned when a warehouse cannot cover a reservation.
var ErrShort = errors.New("inventory: not enough stock")

// Client talks to the inventory service.
type Client struct {
	rpc rpc.Client
}

// New returns a Client over c.
func New(c rpc.Client) *Client {
	return &Client{rpc: c}
}

func encode(v any) rpc.Request {
	body, _ := json.Marshal(v)
	return rpc.Request{Body: body}
}

func decode(resp rpc.Response, err error, v any) error {
	if err != nil {
		return err
	}
	if resp.Status == 409 {
		return ErrShort
	}
	if resp.Status >= 400 {
		return fmt.Errorf("inventory: status %d", resp.Status)
	}
	if v == nil || len(resp.Body) == 0 {
		return nil
	}
	return json.Unmarshal(resp.Body, v)
}

// Lookup returns the stock of sku in every warehouse.
func (c *Client) Lookup(ctx context.Context, sku string) ([]Item, error) {
	var items []Item
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Lookup", encode(map[string]string{"sku": sku}), rpc.Options{Timeout: 2 * time.Second, Retries: 2})
	return items, decode(resp, err, &items)
}

// Count returns the total stock of sku.
func (c *Client) Count(ctx context.Context, sku string) (int, error) {
	items, err := c.Lookup(ctx, sku)
	if err != nil {
		return 0, err
	}
	total := 0
	for _, item := range items {
		total += item.Quantity
	}
	return total, nil
}

// Reserve holds quantity of sku in warehouse for an order.
func (c *Client) Reserve(ctx context.Context, order, sku, warehouse string, quantity int) error {
	if quantity <= 0 {
		return fmt.Errorf("inventory: reserve %d", quantity)
	}
	req := encode(map[string]any{"order": order, "sku": sku, "warehouse": warehouse, "quantity": quantity})
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Reserve", req, rpc.Options{Timeout: 5 * time.Second})
	return decode(resp, err, nil)
}

// Release gives back an order's reservation. It is safe to repeat.
func (c *Client) Release(ctx context.Context, order string) error {
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Release", encode(map[string]string{"order": order}), rpc.Options{Timeout: 5 * time.Second, Retries: 3})
	return decode(resp, err, nil)
}

// Restock adds quantity of sku to warehouse.
func (c *Client) Restock(ctx context.Context, sku, warehouse string, quantity int) error {
	req := encode(Item{SKU: sku, Warehouse: warehouse, Quantity: quantity})
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Restock", req, rpc.Options{Timeout: 10 * time.Second})
	return decode(resp, err, nil)
}

// Transfer moves quantity of sku between warehouses.
func (c *Client) Transfer(ctx context.Context, sku, from, to string, quantity int) error {
	if from == to {
		return nil
	}
	req := encode(map[string]any{"sku": sku, "from": from, "to": to, "quantity": quantity})
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Transfer", req, rpc.Options{Timeout: 15 * time.Second})
	return decode(resp, err, nil)
}

// Warehouses lists the warehouses that stock anything.
func (c *Client) Warehouses(ctx context.Context) ([]string, error) {
	var names []string
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Warehouses", rpc.Request{}, rpc.Options{Timeout: 3 * time.Second, Retries: 1})
	return names, decode(resp, err, &names)
}

// Adjust corrects a stock count after a physical audit.
func (c *Client) Adjust(ctx context.Context, item Item, reason string) error {
	req := encode(map[string]any{"item": item, "reason": reason})
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Adjust", req, rpc.Options{Timeout: 8 * time.Second})
	return decode(resp, err, nil)
}

// Snapshot asks the service to write a stock snapshot; it is slow.
func (c *Client) Snapshot(ctx context.Context, label string) error {
	resp, err := rpc.Call(ctx, c.rpc, "inventory.Snapshot", encode(map[string]string{"label": label}), rpc.Options{Timeout: 60 * time.Second, Retries: 1})
	return decode(resp, err, nil)
}

// Ping checks the service is up.
func (c *Client) Ping(ctx context.Context) bool {
	_, err := rpc.Call(ctx, c.rpc, "inventory.Ping", rpc.Request{}, rpc.Options{Timeout: 1 * time.Second})
	return err == nil
}
