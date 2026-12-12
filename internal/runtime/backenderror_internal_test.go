package runtime

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/url"
	"syscall"
	"testing"
	"time"
)

type statusFailure struct {
	status    int
	temporary bool
	wait      time.Duration
}

func (e statusFailure) Error() string            { return fmt.Sprintf("%d", e.status) }
func (e statusFailure) Temporary() bool          { return e.temporary }
func (e statusFailure) HTTPStatus() int          { return e.status }
func (e statusFailure) RetryWait() time.Duration { return e.wait }

// clientTimeout is net/http's Client.Timeout error: a net.Error that
// times out and is a context.DeadlineExceeded.
type clientTimeout struct{}

func (clientTimeout) Error() string {
	return "context deadline exceeded (Client.Timeout exceeded while awaiting headers)"
}
func (clientTimeout) Timeout() bool        { return true }
func (clientTimeout) Temporary() bool      { return true }
func (clientTimeout) Is(target error) bool { return target == context.DeadlineExceeded }

// What is retried, and what the caller's own context ending is not.
func TestRetryBackendErrorTellsTheCallersContextFromTheClients(t *testing.T) {
	post := func(err error) error {
		return &url.Error{Op: "Post", URL: "http://model/v1/chat/completions", Err: err}
	}
	live := context.Background()
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	expired, stop := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer stop()
	for name, c := range map[string]struct {
		ctx   context.Context
		err   error
		retry bool
		wait  time.Duration
	}{
		"closed with no reply":    {live, post(io.EOF), true, 0},
		"unexpected EOF":          {live, post(io.ErrUnexpectedEOF), true, 0},
		"refused":                 {live, post(&net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}), true, 0},
		"reset":                   {live, post(&net.OpError{Op: "read", Net: "tcp", Err: syscall.ECONNRESET}), true, 0},
		"client timeout":          {live, post(clientTimeout{}), true, 0},
		"client deadline":         {live, post(context.DeadlineExceeded), true, 0},
		"run cancelled":           {cancelled, post(context.Canceled), false, 0},
		"canceled, ctx live":      {live, post(context.Canceled), false, 0},
		"run deadline passed":     {expired, post(context.DeadlineExceeded), false, 0},
		"run ended, refused call": {cancelled, post(&net.OpError{Op: "dial", Err: syscall.ECONNREFUSED}), false, 0},
		"no such host":            {live, post(&net.DNSError{Err: "no such host", Name: "model", IsNotFound: true}), false, 0},
		"bad scheme":              {live, post(errors.New("unsupported protocol scheme")), false, 0},
		"404":                     {live, statusFailure{status: 404}, false, 0},
		"400 over EOF text":       {live, fmt.Errorf("%w: %w", statusFailure{status: 400}, io.EOF), false, 0},
		"429":                     {live, statusFailure{status: 429, temporary: true, wait: 3 * time.Second}, true, 3 * time.Second},
		"503":                     {live, statusFailure{status: 503, temporary: true}, true, 0},
		"plain error":             {live, errors.New("decode"), true, 0},
	} {
		retry, wait := retryBackendError(c.ctx, c.err)
		if retry != c.retry || wait != c.wait {
			t.Errorf("%s: retry %t wait %v, want %t %v", name, retry, wait, c.retry, c.wait)
		}
	}
}
