package config

import (
	"testing"
	"time"
)

func TestParse(t *testing.T) {
	s, err := Parse(map[string]string{"billing.timeout_sec": "7", "billing.attempts": "3", "audit.timeout_ms": "1500", "notify.timeout": "2s"})
	if err != nil {
		t.Fatal(err)
	}
	if s.BillingTimeoutSec != 7 || s.BillingAttempts != 3 || s.AuditTimeoutMS != 1500 || s.NotifyTimeout != 2*time.Second || s.Region != "local" {
		t.Fatalf("%+v", s)
	}
	if _, err := Parse(map[string]string{"billing.attempts": "-1"}); err == nil {
		t.Fatal("negative accepted")
	}
	if _, err := Parse(map[string]string{"nope": "1"}); err == nil {
		t.Fatal("unknown accepted")
	}
}
