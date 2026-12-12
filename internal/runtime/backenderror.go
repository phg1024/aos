package runtime

import (
	"context"
	"errors"
	"io"
	"net"
	"net/url"
	"syscall"
	"time"
)

// BackendError is a failed model call whose driver says whether the same
// request may succeed if sent again. The step retries a temporary one, as
// BackendRetryPolicy says, and ends at once on any other: a 404 or a bad
// key answers the same way twelve times. A call that got no HTTP status
// because the connection closed with no reply, was refused or reset, or
// hit the client's timeout is retried whatever the driver's Temporary says
// (noReply): the HTTP client's *url.Error is a BackendError, and says
// false for these. A call ended by the caller's own context (callerEnded)
// is never retried. An error that is not a BackendError is retried, as
// every error was before drivers told them apart; so is a recorded error
// from before then, which a replay rebuilds as a plain error.
type BackendError interface {
	error
	Temporary() bool
}

// BackendRetryAfter is a BackendError that carries the wait the server
// asked for (retry-after). The retry waits that long instead of the
// policy's delay, capped at the policy's Max.
type BackendRetryAfter interface {
	RetryWait() time.Duration
}

// ErrNoReplyTokens is a call a driver refused before sending: what is left
// of the token budget does not cover the prompt it was about to send, so
// no reply could fit. The step ends as a spent token budget does.
var ErrNoReplyTokens = errors.New("token budget exceeded: no tokens left for a reply")

// retryBackendError reports whether a failed call may be retried, and the
// wait its server asked for, if any.
func retryBackendError(ctx context.Context, err error) (bool, time.Duration) {
	if callerEnded(ctx, err) {
		return false, 0
	}
	if noReply(err) {
		return true, 0
	}
	var failure BackendError
	if !errors.As(err, &failure) {
		return true, 0
	}
	if !failure.Temporary() {
		return false, 0
	}
	var after BackendRetryAfter
	if errors.As(err, &after) {
		return true, after.RetryWait()
	}
	return true, 0
}

// callerEnded reports whether a call ended because its caller's context
// did: the run was cancelled or stopped, or the step's or run's deadline
// (a budget, the run limit) passed. Such a call is never retried. A
// context.DeadlineExceeded while ctx is still live is the HTTP client's
// own timeout, which noReply retries; context.Canceled never is.
func callerEnded(ctx context.Context, err error) bool {
	return errors.Is(err, context.Canceled) || ctx.Err() != nil
}

// noReply reports whether err is a transport failure with no HTTP status:
// a *url.Error or net.Error for a connection closed with no reply (EOF,
// unexpected EOF), refused or reset, or for the client's timeout. Any
// other transport error (no such host, a bad URL) keeps its driver's
// Temporary.
func noReply(err error) bool {
	var status BackendStatus
	if errors.As(err, &status) && status.HTTPStatus() > 0 {
		return false
	}
	var urlErr *url.Error
	var netErr net.Error
	if !errors.As(err, &urlErr) && !errors.As(err, &netErr) {
		return false
	}
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, syscall.ECONNREFUSED) || errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, context.DeadlineExceeded) || (errors.As(err, &netErr) && netErr.Timeout())
}

// BackendStatus is a failed model call that carries the HTTP status its
// server answered with.
type BackendStatus interface {
	HTTPStatus() int
}

// Kinds of failed model call (ModelCallFailure.Kind).
const (
	CallFailRateLimit   = "rate_limit"       // 429
	CallFailServer      = "server_error"     // 5xx: an error, overload or a proxy's 502
	CallFailTimeout     = "timeout_or_stall" // a timeout (408, or the client's), or a connection closed with no reply
	CallFailConnection  = "connection"       // refused, reset or unreachable before a reply
	CallFailRefused     = "refused"          // any other 4xx: the server refuses this request
	CallFailUnclassed   = "other"
	modelCallErrorBound = 300
)

// ModelCallFailure is one failed model call as the trace reports it: which
// attempt of the step it was, what the server said (Status 0 when no reply
// came), its kind, how long it took, and what happens next.
type ModelCallFailure struct {
	Attempt    int
	Status     int
	Kind       string
	Error      string
	Latency    time.Duration
	RetryAfter time.Duration
	// Retrying: the call is sent again after Backoff (zero for a resend
	// after a forced compaction). False: the step gives up on it.
	Retrying bool
	Backoff  time.Duration
}

// classifyCallFailure is a failed call's HTTP status, if a reply came, and
// its kind.
func classifyCallFailure(err error) (int, string) {
	var status BackendStatus
	if errors.As(err, &status) && status.HTTPStatus() > 0 {
		code := status.HTTPStatus()
		switch {
		case code == 429:
			return code, CallFailRateLimit
		case code == 408:
			return code, CallFailTimeout
		case code >= 500:
			return code, CallFailServer
		case code >= 400:
			return code, CallFailRefused
		}
		return code, CallFailUnclassed
	}
	var netErr net.Error
	switch {
	case errors.Is(err, context.DeadlineExceeded), errors.As(err, &netErr) && netErr.Timeout():
		return 0, CallFailTimeout
	case errors.Is(err, io.EOF), errors.Is(err, io.ErrUnexpectedEOF):
		return 0, CallFailTimeout // the server held the call and closed it with no reply
	case errors.Is(err, syscall.ECONNREFUSED), errors.Is(err, syscall.ECONNRESET), errors.As(err, &netErr):
		return 0, CallFailConnection
	}
	return 0, CallFailUnclassed
}

// newModelCallFailure is the report of attempt's failure with err after latency.
func newModelCallFailure(attempt int, err error, latency, retryAfter time.Duration) ModelCallFailure {
	status, kind := classifyCallFailure(err)
	text := err.Error()
	if len(text) > modelCallErrorBound {
		text = text[:modelCallErrorBound-3] + "..."
	}
	return ModelCallFailure{Attempt: attempt, Status: status, Kind: kind, Error: text, Latency: latency, RetryAfter: retryAfter}
}
