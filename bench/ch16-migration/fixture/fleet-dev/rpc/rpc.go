// Package rpc is the fleet's RPC client library. It is owned by the
// platform team; services call it and do not change it.
package rpc

import (
	"context"
	"errors"
	"time"
)

// DefaultTimeout is the deadline the deprecated helpers apply when they are
// given none.
const DefaultTimeout = 30 * time.Second

// Request is a call's payload.
type Request struct {
	Body []byte
}

// Response is a call's reply.
type Response struct {
	Status int
	Body   []byte
}

// Wire is one attempt of a call as a Client sees it.
type Wire struct {
	Method string
	Body   []byte
	// Timeout is the attempt's deadline; 0 means none.
	Timeout time.Duration
	// Attempt counts from 1.
	Attempt int
}

// Client sends one attempt.
type Client interface {
	Do(ctx context.Context, w Wire) (Response, error)
}

// ErrTemporary marks a failure worth retrying; Clients wrap it.
var ErrTemporary = errors.New("rpc: temporary failure")

// ErrBadOptions is returned for Options that cannot be honoured.
var ErrBadOptions = errors.New("rpc: bad options")

// Options are a call's settings.
type Options struct {
	// Timeout is each attempt's deadline. Zero means no deadline.
	Timeout time.Duration
	// Retries is how many more attempts follow a temporary failure of the
	// first. Zero means one attempt. Negative is ErrBadOptions.
	Retries int
}

// Call sends method with req, retrying temporary failures as o allows.
func Call(ctx context.Context, c Client, method string, req Request, o Options) (Response, error) {
	if o.Retries < 0 || o.Timeout < 0 {
		return Response{}, ErrBadOptions
	}
	for attempt := 1; ; attempt++ {
		if err := ctx.Err(); err != nil {
			return Response{}, err
		}
		resp, err := c.Do(ctx, Wire{Method: method, Body: req.Body, Timeout: o.Timeout, Attempt: attempt})
		if err == nil || !errors.Is(err, ErrTemporary) || attempt > o.Retries {
			return resp, err
		}
	}
}

// CallTimeout sends method with a deadline of timeoutSec seconds.
// timeoutSec <= 0 means DefaultTimeout. It makes one attempt.
//
// Deprecated: use Call. See MIGRATION.md.
func CallTimeout(ctx context.Context, c Client, method string, req Request, timeoutSec int) (Response, error) {
	return Call(ctx, c, method, req, Options{Timeout: seconds(timeoutSec)})
}

// CallRetry sends method with a deadline of timeoutSec seconds per attempt,
// making at most attempts attempts in all. timeoutSec <= 0 means
// DefaultTimeout; attempts <= 1 means one attempt.
//
// Deprecated: use Call. See MIGRATION.md.
func CallRetry(ctx context.Context, c Client, method string, req Request, timeoutSec, attempts int) (Response, error) {
	retries := attempts - 1
	if retries < 0 {
		retries = 0
	}
	return Call(ctx, c, method, req, Options{Timeout: seconds(timeoutSec), Retries: retries})
}

func seconds(n int) time.Duration {
	if n <= 0 {
		return DefaultTimeout
	}
	return time.Duration(n) * time.Second
}
