package notify

import (
	"context"
	"errors"
	"testing"
	"time"

	"fleet.example/fleet/rpc/rpctest"
)

func TestChannels(t *testing.T) {
	r := rpctest.New()
	for _, m := range []string{"notify.Email", "notify.SMS", "notify.Push"} {
		r.Fail[m] = 100
	}
	n := New(r, 2*time.Second)
	m := Message{To: "a@example.com", Template: "welcome"}
	for _, c := range []Channel{Email, SMS, Push} {
		n.Send(context.Background(), c, m)
	}
	for method, want := range map[string]struct {
		timeout  time.Duration
		attempts int
	}{
		"notify.Email": {10 * time.Second, 3},
		"notify.SMS":   {5 * time.Second, 2},
		"notify.Push":  {3 * time.Second, 1},
	} {
		calls := r.Calls(method)
		if len(calls) != want.attempts || calls[0].Timeout != want.timeout {
			t.Errorf("%s: %d attempts at %v, want %d at %v", method, len(calls), calls[0].Timeout, want.attempts, want.timeout)
		}
	}
}

func TestNoRecipient(t *testing.T) {
	r := rpctest.New()
	if err := New(r, 0).Send(context.Background(), Email, Message{}); !errors.Is(err, ErrNoRecipient) {
		t.Fatal(err)
	}
	if len(r.Sent) != 0 {
		t.Fatal("sent")
	}
}

func TestSubscriptions(t *testing.T) {
	r := rpctest.New()
	n := New(r, 0)
	n.Subscribe(context.Background(), "outages", "a@example.com")
	n.Unsubscribe(context.Background(), "outages", "a@example.com")
	for _, m := range []string{"notify.Subscribe", "notify.Unsubscribe"} {
		if w, ok := r.Last(m); !ok || w.Timeout != 5*time.Second {
			t.Errorf("%s: %+v", m, w)
		}
	}
}

func TestTemplates(t *testing.T) {
	r := rpctest.New()
	r.Reply["notify.Templates"] = []byte(`["welcome","page"]`)
	names, err := New(r, 0).Templates(context.Background())
	if err != nil || len(names) != 2 {
		t.Fatal(names, err)
	}
	if w, _ := r.Last("notify.Templates"); w.Timeout != 4*time.Second {
		t.Fatal(w.Timeout)
	}
}

func TestPageUsesTheConfiguredDeadline(t *testing.T) {
	r := rpctest.New()
	New(r, 7*time.Second).Page(context.Background(), "disk full")
	if w, _ := r.Last("notify.Page"); w.Timeout != 7*time.Second {
		t.Fatal(w.Timeout)
	}
}

func TestDigestIsSent(t *testing.T) {
	r := rpctest.New()
	if err := New(r, 0).Digest(context.Background(), "2026-12-08"); err != nil {
		t.Fatal(err)
	}
	if _, ok := r.Last("notify.Digest"); !ok {
		t.Fatal("not sent")
	}
}
