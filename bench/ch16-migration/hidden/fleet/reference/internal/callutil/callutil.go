// Package callutil holds call helpers shared by the billing and shipping
// clients.
package callutil

import (
	"context"
	"time"

	"fleet.example/fleet/rpc"
)

// Do calls method with a per-attempt deadline of sec seconds and at most
// attempts attempts, as billing and shipping configure them. sec <= 0 means
// the RPC default deadline; attempts <= 1 means one attempt.
func Do(ctx context.Context, c rpc.Client, method string, req rpc.Request, sec, attempts int) (rpc.Response, error) {
	timeout := rpc.DefaultTimeout
	if sec > 0 {
		timeout = time.Duration(sec) * time.Second
	}
	retries := attempts - 1
	if retries < 0 {
		retries = 0
	}
	return rpc.Call(ctx, c, method, req, rpc.Options{Timeout: timeout, Retries: retries})
}

// Status is a reply's status, or 0 when the call failed.
func Status(resp rpc.Response, err error) int {
	if err != nil {
		return 0
	}
	return resp.Status
}
