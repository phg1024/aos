// Package rpctest is a recording rpc.Client for tests.
package rpctest

import (
	"context"
	"fmt"
	"sync"

	"fleetdev.example/dev/rpc"
)

// Recorder records every attempt it is sent. A method listed in Fail fails
// that many attempts with rpc.ErrTemporary before it succeeds; Reply holds
// each method's reply body.
type Recorder struct {
	mu    sync.Mutex
	Fail  map[string]int
	Reply map[string][]byte
	Sent  []rpc.Wire
}

// New returns an empty Recorder.
func New() *Recorder {
	return &Recorder{Fail: map[string]int{}, Reply: map[string][]byte{}}
}

// Do implements rpc.Client.
func (r *Recorder) Do(_ context.Context, w rpc.Wire) (rpc.Response, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.Sent = append(r.Sent, w)
	if r.Fail[w.Method] > 0 {
		r.Fail[w.Method]--
		return rpc.Response{}, fmt.Errorf("%s: %w", w.Method, rpc.ErrTemporary)
	}
	return rpc.Response{Status: 200, Body: r.Reply[w.Method]}, nil
}

// Calls returns the attempts sent for method, in order.
func (r *Recorder) Calls(method string) []rpc.Wire {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []rpc.Wire
	for _, w := range r.Sent {
		if w.Method == method {
			out = append(out, w)
		}
	}
	return out
}

// Last returns the last attempt sent for method, and whether there was one.
func (r *Recorder) Last(method string) (rpc.Wire, bool) {
	calls := r.Calls(method)
	if len(calls) == 0 {
		return rpc.Wire{}, false
	}
	return calls[len(calls)-1], true
}

// Reset forgets what was sent.
func (r *Recorder) Reset() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.Sent = nil
}
