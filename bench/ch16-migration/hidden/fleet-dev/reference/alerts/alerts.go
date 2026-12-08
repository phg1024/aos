// Package alerts raises operator alerts.
package alerts

import (
	"context"
	"time"

	"fleetdev.example/dev/rpc"
)

// Alerter raises alerts.
type Alerter struct {
	rpc     rpc.Client
	timeout time.Duration
}

// New returns an Alerter; timeout is config.Settings.AlertTimeout.
func New(c rpc.Client, timeout time.Duration) *Alerter { return &Alerter{rpc: c, timeout: timeout} }

// Raise raises an alert.
func (a *Alerter) Raise(ctx context.Context, text string) error {
	_, err := rpc.Call(ctx, a.rpc, "alerts.Raise", rpc.Request{Body: []byte(text)}, rpc.Options{Timeout: wholeSeconds(a.timeout)})
	return err
}

// Resolve resolves an alert; the service picks the deadline.
func (a *Alerter) Resolve(ctx context.Context, id string) error {
	_, err := rpc.Call(ctx, a.rpc, "alerts.Resolve", rpc.Request{Body: []byte(id)}, rpc.Options{Timeout: rpc.DefaultTimeout})
	return err
}

// Escalate escalates an alert, trying up to tries times.
func (a *Alerter) Escalate(ctx context.Context, id string, tries int) error {
	retries := tries - 1
	if retries < 0 {
		retries = 0
	}
	_, err := rpc.Call(ctx, a.rpc, "alerts.Escalate", rpc.Request{Body: []byte(id)}, rpc.Options{Timeout: 3 * time.Second, Retries: retries})
	return err
}

// wholeSeconds is d cut to whole seconds, or the RPC default when that is
// zero or less.
func wholeSeconds(d time.Duration) time.Duration {
	if s := d / time.Second; s > 0 {
		return s * time.Second
	}
	return rpc.DefaultTimeout
}
