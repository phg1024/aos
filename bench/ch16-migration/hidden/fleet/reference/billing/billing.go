// Package billing is the client for the billing service.
package billing

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/internal/callutil"
	"fleet.example/fleet/inventory"
	"fleet.example/fleet/rpc"
)

// Charge is a payment request.
type Charge struct {
	Order    string `json:"order"`
	Customer string `json:"customer"`
	Cents    int64  `json:"cents"`
	Currency string `json:"currency"`
}

// ErrDeclined is returned when the payment is declined.
var ErrDeclined = errors.New("billing: declined")

// Client talks to the billing service.
type Client struct {
	rpc rpc.Client
	cfg config.Settings
	inv *inventory.Client
}

// New returns a Client. inv releases an order's stock when its charge is
// declined.
func New(c rpc.Client, cfg config.Settings, inv *inventory.Client) *Client {
	return &Client{rpc: c, cfg: cfg, inv: inv}
}

func encode(v any) rpc.Request {
	b, _ := json.Marshal(v)
	return rpc.Request{Body: b}
}

func check(resp rpc.Response, err error) error {
	if err != nil {
		return err
	}
	switch {
	case resp.Status == 402:
		return ErrDeclined
	case resp.Status >= 400:
		return fmt.Errorf("billing: status %d", resp.Status)
	}
	return nil
}

// Charge takes a payment. A declined charge releases the order's stock.
func (c *Client) Charge(ctx context.Context, ch Charge) error {
	if ch.Cents <= 0 {
		return fmt.Errorf("billing: charge of %d cents", ch.Cents)
	}
	err := check(callutil.Do(ctx, c.rpc, "billing.Charge", encode(ch), c.cfg.BillingTimeoutSec, c.cfg.BillingAttempts))
	if errors.Is(err, ErrDeclined) && c.inv != nil {
		if rerr := c.inv.Release(ctx, ch.Order); rerr != nil {
			return fmt.Errorf("%w (release: %v)", err, rerr)
		}
	}
	return err
}

// Refund returns cents of an order's payment.
func (c *Client) Refund(ctx context.Context, order string, cents int64) error {
	return check(callutil.Do(ctx, c.rpc, "billing.Refund", encode(map[string]any{"order": order, "cents": cents}), c.cfg.BillingTimeoutSec, c.cfg.BillingAttempts))
}

// Invoice issues an order's invoice.
func (c *Client) Invoice(ctx context.Context, order string) error {
	return check(callutil.Do(ctx, c.rpc, "billing.Invoice", encode(map[string]string{"order": order}), c.cfg.BillingTimeoutSec, c.cfg.BillingAttempts))
}

// Void cancels an order's open invoice.
func (c *Client) Void(ctx context.Context, order string) error {
	return check(callutil.Do(ctx, c.rpc, "billing.Void", encode(map[string]string{"order": order}), c.cfg.BillingTimeoutSec, 1))
}

// Balance returns a customer's balance in cents.
func (c *Client) Balance(ctx context.Context, customer string) (int64, error) {
	resp, err := rpc.Call(ctx, c.rpc, "billing.Balance", encode(map[string]string{"customer": customer}), rpc.Options{Timeout: deadline(c.cfg.BillingTimeoutSec)})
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

// History returns a customer's charges.
func (c *Client) History(ctx context.Context, customer string) ([]Charge, error) {
	resp, err := rpc.Call(ctx, c.rpc, "billing.History", encode(map[string]string{"customer": customer}), rpc.Options{Timeout: deadline(c.cfg.BillingTimeoutSec), Retries: retries(c.cfg.BillingAttempts)})
	if err := check(resp, err); err != nil {
		return nil, err
	}
	var charges []Charge
	if len(resp.Body) > 0 {
		if err := json.Unmarshal(resp.Body, &charges); err != nil {
			return nil, err
		}
	}
	return charges, nil
}

// Authorize places a hold for a charge without taking it.
func (c *Client) Authorize(ctx context.Context, ch Charge) error {
	return check(rpc.Call(ctx, c.rpc, "billing.Authorize", encode(ch), rpc.Options{Timeout: 10 * time.Second, Retries: retries(c.cfg.BillingAttempts)}))
}

// Capture takes an authorized charge.
func (c *Client) Capture(ctx context.Context, order string) error {
	return check(rpc.Call(ctx, c.rpc, "billing.Capture", encode(map[string]string{"order": order}), rpc.Options{Timeout: 10 * time.Second}))
}

// Statement builds a customer's monthly statement; it is slow.
func (c *Client) Statement(ctx context.Context, customer, month string) error {
	return check(rpc.Call(ctx, c.rpc, "billing.Statement", encode(map[string]string{"customer": customer, "month": month}), rpc.Options{Timeout: 30 * time.Second}))
}

// Dispute opens a dispute; the service checks with the card network, so
// it gets twice the usual deadline.
func (c *Client) Dispute(ctx context.Context, order, reason string) error {
	return check(rpc.Call(ctx, c.rpc, "billing.Dispute", encode(map[string]string{"order": order, "reason": reason}), rpc.Options{Timeout: deadline(c.cfg.BillingTimeoutSec * 2), Retries: 1}))
}

// Rates returns exchange rates against USD.
func (c *Client) Rates(ctx context.Context) (map[string]float64, error) {
	resp, err := rpc.Call(ctx, c.rpc, "billing.Rates", rpc.Request{}, rpc.Options{Timeout: 5 * time.Second, Retries: 2})
	if err := check(resp, err); err != nil {
		return nil, err
	}
	rates := map[string]float64{}
	if len(resp.Body) > 0 {
		if err := json.Unmarshal(resp.Body, &rates); err != nil {
			return nil, err
		}
	}
	return rates, nil
}

// Ping checks the service is up.
func (c *Client) Ping(ctx context.Context) bool {
	_, err := rpc.Call(ctx, c.rpc, "billing.Ping", rpc.Request{}, rpc.Options{Timeout: time.Second})
	return err == nil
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
