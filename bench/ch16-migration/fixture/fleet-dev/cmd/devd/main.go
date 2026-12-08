// Command devd runs the dev services against a loopback control plane.
package main

import (
	"context"
	"fmt"

	"fleetdev.example/dev/config"
	"fleetdev.example/dev/orders"
	r "fleetdev.example/dev/rpc"
)

type loopback struct{}

func (loopback) Do(context.Context, r.Wire) (r.Response, error) { return r.Response{Status: 200}, nil }

func register(ctx context.Context, c r.Client) error {
	_, err := r.CallRetry(ctx, c, "control.Register", r.Request{}, 5, 3)
	return err
}

func heartbeat(ctx context.Context, c r.Client) error {
	_, err := r.CallTimeout(ctx, c, "control.Heartbeat", r.Request{}, 2)
	return err
}

func main() {
	ctx := context.Background()
	c := loopback{}
	if err := register(ctx, c); err != nil {
		panic(err)
	}
	_ = orders.New(c, config.Settings{})
	fmt.Println("devd up", heartbeat(ctx, c) == nil)
}
