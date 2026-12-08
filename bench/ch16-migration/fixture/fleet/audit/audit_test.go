package audit

import (
	"context"
	"testing"
	"time"

	"fleet.example/fleet/config"
	"fleet.example/fleet/rpc/rpctest"
)

func settings() config.Settings {
	s := config.Default()
	s.AuditTimeoutMS = 3000
	return s
}

func TestAppendAndFlushUseTheConfiguredDeadline(t *testing.T) {
	r := rpctest.New()
	r.Fail["audit.Flush"] = 100
	l := New(r, settings())
	if err := l.Append(context.Background(), Entry{Actor: "ops", Action: "restart", Object: "fleetd"}); err != nil {
		t.Fatal(err)
	}
	l.Flush(context.Background())
	if w, _ := r.Last("audit.Append"); w.Timeout != 3*time.Second {
		t.Errorf("append %v", w.Timeout)
	}
	if calls := r.Calls("audit.Flush"); len(calls) != 3 || calls[0].Timeout != 3*time.Second {
		t.Errorf("flush %+v", calls)
	}
}

func TestAppendNeedsActorAndAction(t *testing.T) {
	if err := New(rpctest.New(), settings()).Append(context.Background(), Entry{Actor: "ops"}); err == nil {
		t.Fatal("accepted")
	}
}

func TestRotate(t *testing.T) {
	r := rpctest.New()
	New(r, settings()).Rotate(context.Background())
	if w, _ := r.Last("audit.Rotate"); w.Timeout != 20*time.Second {
		t.Fatal(w.Timeout)
	}
}

func TestQueryAndExport(t *testing.T) {
	r := rpctest.New()
	r.Reply["audit.Query"] = []byte(`[{"actor":"ops","action":"restart","object":"fleetd"}]`)
	l := New(r, settings())
	entries, err := l.Query(context.Background(), "actor=ops", 4*time.Second)
	if err != nil || len(entries) != 1 {
		t.Fatal(entries, err)
	}
	l.Export(context.Background(), "s3://archive", 90*time.Second)
	if w, _ := r.Last("audit.Query"); w.Timeout != 4*time.Second {
		t.Errorf("query %v", w.Timeout)
	}
	if w, _ := r.Last("audit.Export"); w.Timeout != 90*time.Second {
		t.Errorf("export %v", w.Timeout)
	}
}

func TestVerifyRetries(t *testing.T) {
	r := rpctest.New()
	r.Fail["audit.Verify"] = 2
	if err := New(r, settings()).Verify(context.Background(), 3); err != nil {
		t.Fatal(err)
	}
	if n := len(r.Calls("audit.Verify")); n != 3 {
		t.Fatal(n)
	}
}
