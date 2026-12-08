// Package reports builds reports.
package reports

import (
	"context"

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
	_, err := rpc.CallTimeout(ctx, b.rpc, "reports.Daily", rpc.Request{}, b.cfg.ReportsTimeoutMS/1000)
	return err
}

// Weekly builds the weekly report; it is cached, so one try more than
// orders use is cheap.
func (b *Builder) Weekly(ctx context.Context) error {
	_, err := rpc.CallRetry(ctx, b.rpc, "reports.Weekly", rpc.Request{}, 20, b.cfg.OrdersAttempts+1)
	return err
}

// Orders builds the order report through the shared helper.
func (b *Builder) Orders(ctx context.Context) error {
	_, err := rpcwrap.Call(ctx, b.rpc, "reports.Orders", rpc.Request{}, 15, 2)
	return err
}

// Export exports a report.
func (b *Builder) Export(ctx context.Context, name string) error {
	_, err := rpc.CallRetry(ctx, b.rpc, "reports.Export", rpc.Request{Body: []byte(name)}, 30, 2)
	return err
}
