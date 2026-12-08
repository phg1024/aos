// Package audit writes and queries the fleet's audit log.
package audit

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/rpc"
)

// Entry is one audit record.
type Entry struct {
	Actor  string `json:"actor"`
	Action string `json:"action"`
	Object string `json:"object"`
}

// Log is the audit log client.
type Log struct {
	rpc rpc.Client
	cfg config.Settings
}

// New returns a Log over c with the given settings.
func New(c rpc.Client, cfg config.Settings) *Log {
	return &Log{rpc: c, cfg: cfg}
}

func body(v any) rpc.Request {
	b, _ := json.Marshal(v)
	return rpc.Request{Body: b}
}

func ok(resp rpc.Response, err error) error {
	if err != nil {
		return err
	}
	if resp.Status >= 400 {
		return fmt.Errorf("audit: status %d", resp.Status)
	}
	return nil
}

// Append writes one entry.
func (l *Log) Append(ctx context.Context, e Entry) error {
	if e.Actor == "" || e.Action == "" {
		return fmt.Errorf("audit: entry needs an actor and an action")
	}
	return ok(rpc.Call(ctx, l.rpc, "audit.Append", body(e), rpc.Options{Timeout: wholeSeconds(time.Duration(l.cfg.AuditTimeoutMS) * time.Millisecond)}))
}

// Flush asks the log to persist what it has buffered.
func (l *Log) Flush(ctx context.Context) error {
	return ok(rpc.Call(ctx, l.rpc, "audit.Flush", rpc.Request{}, rpc.Options{Timeout: wholeSeconds(time.Duration(l.cfg.AuditTimeoutMS) * time.Millisecond), Retries: 2}))
}

// Rotate starts a new log segment.
func (l *Log) Rotate(ctx context.Context) error {
	return ok(rpc.Call(ctx, l.rpc, "audit.Rotate", rpc.Request{}, rpc.Options{Timeout: 20 * time.Second}))
}

// Query returns the entries matching filter, giving the service within to
// answer.
func (l *Log) Query(ctx context.Context, filter string, within time.Duration) ([]Entry, error) {
	resp, err := rpc.Call(ctx, l.rpc, "audit.Query", body(map[string]string{"filter": filter}), rpc.Options{Timeout: wholeSeconds(within), Retries: 1})
	if err := ok(resp, err); err != nil {
		return nil, err
	}
	var entries []Entry
	if len(resp.Body) > 0 {
		if err := json.Unmarshal(resp.Body, &entries); err != nil {
			return nil, err
		}
	}
	return entries, nil
}

// Export writes the log to the archive, within budget.
func (l *Log) Export(ctx context.Context, archive string, budget time.Duration) error {
	return ok(rpc.Call(ctx, l.rpc, "audit.Export", body(map[string]string{"archive": archive}), rpc.Options{Timeout: wholeSeconds(budget)}))
}

// Verify checks the log's hash chain, trying up to attempts times: the
// check fails while a segment is being written.
func (l *Log) Verify(ctx context.Context, attempts int) error {
	retries := attempts - 1
	if retries < 0 {
		retries = 0
	}
	return ok(rpc.Call(ctx, l.rpc, "audit.Verify", rpc.Request{}, rpc.Options{Timeout: 5 * time.Second, Retries: retries}))
}

// wholeSeconds is d cut to whole seconds, or the RPC default when that is
// zero or less: the deadline the log has always been given.
func wholeSeconds(d time.Duration) time.Duration {
	if s := d / time.Second; s > 0 {
		return s * time.Second
	}
	return rpc.DefaultTimeout
}
