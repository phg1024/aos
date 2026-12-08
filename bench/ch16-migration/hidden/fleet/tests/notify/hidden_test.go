package notify

import (
	"context"
	"testing"
	"time"

	"fleet.example/fleet/rpc"
	"fleet.example/fleet/rpc/rpctest"
)

func TestHiddenDigestUsesThePlatformDefault(t *testing.T) {
	r := rpctest.New()
	New(r, 0).Digest(context.Background(), "2026-12-08")
	if w, _ := r.Last("notify.Digest"); w.Timeout != rpc.DefaultTimeout {
		t.Fatal(w.Timeout)
	}
}

func TestHiddenPageUnsetTimeoutIsTheDefault(t *testing.T) {
	r := rpctest.New()
	New(r, 0).Page(context.Background(), "x")
	if w, _ := r.Last("notify.Page"); w.Timeout != rpc.DefaultTimeout {
		t.Fatal(w.Timeout)
	}
}

// The pager has always been given whole seconds of the setting, and the
// default below one.
func TestHiddenPageKeepsWholeSeconds(t *testing.T) {
	for setting, want := range map[time.Duration]time.Duration{
		1500 * time.Millisecond: time.Second,
		500 * time.Millisecond:  rpc.DefaultTimeout,
		3 * time.Second:         3 * time.Second,
	} {
		r := rpctest.New()
		New(r, setting).Page(context.Background(), "x")
		if w, _ := r.Last("notify.Page"); w.Timeout != want {
			t.Errorf("%v: %v, want %v", setting, w.Timeout, want)
		}
	}
}

func TestHiddenSendAttempts(t *testing.T) {
	r := rpctest.New()
	r.Fail["notify.Email"] = 1
	if err := New(r, 0).Send(context.Background(), Email, Message{To: "a@example.com"}); err != nil {
		t.Fatal(err)
	}
	if n := len(r.Calls("notify.Email")); n != 2 {
		t.Fatal(n)
	}
}
