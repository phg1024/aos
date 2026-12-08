// Package reports builds reports.
package reports

import (
	"context"
	"time"

	"fleetdev.example/dev/config"
	"fleetdev.example/dev/internal/rpcwrap"
	"fleetdev.example/dev/rpc"
)

// Builder builds reports.
type Builder struct {
	rpc rpc.Client
	cfg config.Settings
}

// New returns a Builder.
func New(c rpc.Client, cfg config.Settings) *Builder { return &Builder{rpc: c, cfg: cfg} }

// Daily builds the daily report.
func (b *Builder) Daily(ctx context.Context) error {
	_, err := rpc.Call(ctx, b.rpc, "reports.Daily", rpc.Request{}, rpc.Options{Timeout: wholeSeconds(time.Duration(b.cfg.ReportsTimeoutMS) * time.Millisecond)})
	return err
}

// Weekly builds the weekly report; it is cached, so one try more than
// orders use is cheap.
func (b *Builder) Weekly(ctx context.Context) error {
	retries := b.cfg.OrdersAttempts
	if retries < 0 {
		retries = 0
	}
	_, err := rpc.Call(ctx, b.rpc, "reports.Weekly", rpc.Request{}, rpc.Options{Timeout: 20 * time.Second, Retries: retries})
	return err
}

// Orders builds the order report through the shared helper.
func (b *Builder) Orders(ctx context.Context) error {
	_, err := rpcwrap.Call(ctx, b.rpc, "reports.Orders", rpc.Request{}, 15, 2)
	return err
}

// Export exports a report.
func (b *Builder) Export(ctx context.Context, name string) error {
	_, err := rpc.Call(ctx, b.rpc, "reports.Export", rpc.Request{Body: []byte(name)}, rpc.Options{Timeout: 30 * time.Second, Retries: 1})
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
