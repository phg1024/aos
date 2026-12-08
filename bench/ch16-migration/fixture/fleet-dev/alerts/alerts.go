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
	_, err := rpc.CallTimeout(ctx, a.rpc, "alerts.Raise", rpc.Request{Body: []byte(text)}, int(a.timeout.Seconds()))
	return err
}

// Resolve resolves an alert; the service picks the deadline.
func (a *Alerter) Resolve(ctx context.Context, id string) error {
	_, err := rpc.CallTimeout(ctx, a.rpc, "alerts.Resolve", rpc.Request{Body: []byte(id)}, 0)
	return err
}

// Escalate escalates an alert, trying up to tries times.
func (a *Alerter) Escalate(ctx context.Context, id string, tries int) error {
	_, err := rpc.CallRetry(ctx, a.rpc, "alerts.Escalate", rpc.Request{Body: []byte(id)}, 3, tries)
	return err
}
