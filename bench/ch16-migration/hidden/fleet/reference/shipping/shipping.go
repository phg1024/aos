// Package shipping is the client for the carrier gateway.
package shipping

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"example.org/backoff"
	"fleet.example/fleet/config"
	"fleet.example/fleet/internal/callutil"
	"fleet.example/fleet/inventory"
	"fleet.example/fleet/rpc"
)

// Parcel is one shipment.
type Parcel struct {
	Order     string  `json:"order"`
	Warehouse string  `json:"warehouse"`
	WeightKG  float64 `json:"weight_kg"`
	Country   string  `json:"country"`
}

// Client talks to the carrier gateway.
type Client struct {
	rpc    rpc.Client
	cfg    config.Settings
	inv    *inventory.Client
	policy backoff.Policy
}

// New returns a Client. inv moves stock to the shipping warehouse.
func New(c rpc.Client, cfg config.Settings, inv *inventory.Client) *Client {
	return &Client{rpc: c, cfg: cfg, inv: inv, policy: backoff.Default}
}

func encode(v any) rpc.Request {
	b, _ := json.Marshal(v)
	return rpc.Request{Body: b}
}

func check(resp rpc.Response, err error) error {
	if err != nil {
		return err
	}
	if resp.Status >= 400 {
		return fmt.Errorf("shipping: status %d", resp.Status)
	}
	return nil
}

// Quote prices a parcel.
func (c *Client) Quote(ctx context.Context, p Parcel) (int64, error) {
	resp, err := callutil.Do(ctx, c.rpc, "shipping.Quote", encode(p), c.cfg.ShippingTimeoutSec, c.cfg.ShippingAttempts)
	if err := check(resp, err); err != nil {
		return 0, err
	}
	var out struct {
		Cents int64 `json:"cents"`
	}
	if len(resp.Body) > 0 {
		if err := json.Unmarshal(resp.Body, &out); err != nil {
			return 0, err
		}
	}
	return out.Cents, nil
}

// Book books a parcel's pickup, moving its stock to the hub first.
func (c *Client) Book(ctx context.Context, p Parcel, hub string) error {
	if c.inv != nil && p.Warehouse != hub {
		if err := c.inv.Transfer(ctx, p.Order, p.Warehouse, hub, 1); err != nil {
			return err
		}
	}
	return check(callutil.Do(ctx, c.rpc, "shipping.Book", encode(p), c.cfg.ShippingTimeoutSec, c.cfg.ShippingAttempts))
}

// Cancel cancels a booking.
func (c *Client) Cancel(ctx context.Context, order string) error {
	return check(callutil.Do(ctx, c.rpc, "shipping.Cancel", encode(map[string]string{"order": order}), c.cfg.ShippingTimeoutSec, c.cfg.ShippingAttempts))
}

// Label fetches a booking's label.
func (c *Client) Label(ctx context.Context, order string) ([]byte, error) {
	resp, err := callutil.Do(ctx, c.rpc, "shipping.Label", encode(map[string]string{"order": order}), c.cfg.ShippingTimeoutSec, 1)
	if err := check(resp, err); err != nil {
		return nil, err
	}
	return resp.Body, nil
}

// Track returns a parcel's last known status.
func (c *Client) Track(ctx context.Context, order string) (string, error) {
	resp, err := rpc.Call(ctx, c.rpc, "shipping.Track", encode(map[string]string{"order": order}), rpc.Options{Timeout: 5 * time.Second})
	if err := check(resp, err); err != nil {
		return "", err
	}
	return string(resp.Body), nil
}

// TrackMany tracks several parcels, skipping those the gateway cannot
// find.
func (c *Client) TrackMany(ctx context.Context, orders []string) map[string]string {
	out := map[string]string{}
	for _, order := range orders {
		resp, err := rpc.Call(ctx, c.rpc, "shipping.Track", encode(map[string]string{"order": order}), rpc.Options{Timeout: 2 * time.Second})
		if check(resp, err) == nil {
			out[order] = string(resp.Body)
		}
	}
	return out
}

// Rates fetches the carrier rate card. The gateway caches it, so one more
// try than the configured attempts is cheap.
func (c *Client) Rates(ctx context.Context) ([]byte, error) {
	resp, err := rpc.Call(ctx, c.rpc, "shipping.Rates", rpc.Request{}, rpc.Options{Timeout: deadline(c.cfg.ShippingTimeoutSec), Retries: retries(c.cfg.ShippingAttempts + 1)})
	if err := check(resp, err); err != nil {
		return nil, err
	}
	return resp.Body, nil
}

// Manifest submits the day's manifest to the carrier.
func (c *Client) Manifest(ctx context.Context, day string, orders []string) error {
	req := encode(map[string]any{"day": day, "orders": orders})
	return check(rpc.Call(ctx, c.rpc, "shipping.Manifest", req, rpc.Options{Timeout: 30 * time.Second, Retries: retries(c.cfg.ShippingAttempts)}))
}

// Pickup asks the carrier for a pickup, trying up to n times. It returns
// the longest the whole exchange could have taken under the client's
// backoff policy.
func (c *Client) Pickup(ctx context.Context, warehouse string, n int) (time.Duration, error) {
	if n < 1 {
		n = 1
	}
	budget := backoff.CallTimeout(c.policy, 10*time.Second, n)
	var err error
	for i := 0; i < n; i++ {
		var resp rpc.Response
		resp, err = rpc.Call(ctx, c.rpc, "shipping.Pickup", encode(map[string]string{"warehouse": warehouse}), rpc.Options{Timeout: 10 * time.Second})
		if err = check(resp, err); err == nil {
			break
		}
	}
	return budget, err
}

// Customs files a customs declaration; the gateway needs five seconds
// more than a booking.
func (c *Client) Customs(ctx context.Context, p Parcel) error {
	if p.Country == "" {
		return fmt.Errorf("shipping: customs needs a country")
	}
	return check(rpc.Call(ctx, c.rpc, "shipping.Customs", encode(p), rpc.Options{Timeout: deadline(c.cfg.ShippingTimeoutSec + 5)}))
}

// Zones lists the delivery zones.
func (c *Client) Zones(ctx context.Context) ([]string, error) {
	resp, err := rpc.Call(ctx, c.rpc, "shipping.Zones", rpc.Request{}, rpc.Options{Timeout: 3 * time.Second, Retries: 2})
	if err := check(resp, err); err != nil {
		return nil, err
	}
	var zones []string
	if len(resp.Body) > 0 {
		if err := json.Unmarshal(resp.Body, &zones); err != nil {
			return nil, err
		}
	}
	return zones, nil
}

// deadline is a configured deadline in seconds, or the RPC default when
// it is not set.
func deadline(sec int) time.Duration {
	if sec > 0 {
		return time.Duration(sec) * time.Second
	}
	return rpc.DefaultTimeout
}

// retries is the retries after the first of a configured number of
// attempts; anything below two is one attempt.
func retries(attempts int) int {
	if attempts > 1 {
		return attempts - 1
	}
	return 0
}
