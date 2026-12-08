// Package rpcwrap holds the call helper orders and reports share.
package rpcwrap

import (
	"context"
	"time"

	"fleetdev.example/dev/rpc"
)

// Call calls method with sec seconds per attempt (<= 0: the RPC default)
// and tries attempts in all (<= 1: once).
func Call(ctx context.Context, c rpc.Client, method string, req rpc.Request, sec, tries int) (rpc.Response, error) {
	timeout := rpc.DefaultTimeout
	if sec > 0 {
		timeout = time.Duration(sec) * time.Second
	}
	retries := tries - 1
	if retries < 0 {
		retries = 0
	}
	return rpc.Call(ctx, c, method, req, rpc.Options{Timeout: timeout, Retries: retries})
}
