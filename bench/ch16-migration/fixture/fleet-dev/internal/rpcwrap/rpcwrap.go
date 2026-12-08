// Package rpcwrap holds the call helper orders and reports share.
package rpcwrap

import (
	"context"

	"fleetdev.example/dev/rpc"
)

// Call calls method with sec seconds per attempt (<= 0: the RPC default)
// and tries attempts in all (<= 1: once).
func Call(ctx context.Context, c rpc.Client, method string, req rpc.Request, sec, tries int) (rpc.Response, error) {
	return rpc.CallRetry(ctx, c, method, req, sec, tries)
}
