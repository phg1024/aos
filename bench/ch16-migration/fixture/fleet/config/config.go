// Package config holds the fleet's service settings, as read from the
// environment or a settings file.
package config

import (
	"fmt"
	"strconv"
	"strings"
	"time"
)

// Settings are the services' tunables. A zero value means "not set": the
// service uses its RPC default.
type Settings struct {
	// BillingTimeoutSec is the billing service's per-call deadline in
	// seconds.
	BillingTimeoutSec int
	// BillingAttempts is how many times billing tries a call in all.
	BillingAttempts int
	// ShippingTimeoutSec and ShippingAttempts are shipping's.
	ShippingTimeoutSec int
	ShippingAttempts   int
	// AuditTimeoutMS is the audit log writer's deadline in milliseconds.
	AuditTimeoutMS int
	// NotifyTimeout is the notifier's deadline.
	NotifyTimeout time.Duration
	// Region names the deployment.
	Region string
}

// Default is what a fresh deployment runs with: nothing set.
func Default() Settings {
	return Settings{Region: "local"}
}

// Parse reads settings from key=value pairs. Unknown keys are an error.
func Parse(values map[string]string) (Settings, error) {
	s := Default()
	for key, raw := range values {
		raw = strings.TrimSpace(raw)
		var err error
		switch key {
		case "billing.timeout_sec":
			s.BillingTimeoutSec, err = nonNegative(raw)
		case "billing.attempts":
			s.BillingAttempts, err = nonNegative(raw)
		case "shipping.timeout_sec":
			s.ShippingTimeoutSec, err = nonNegative(raw)
		case "shipping.attempts":
			s.ShippingAttempts, err = nonNegative(raw)
		case "audit.timeout_ms":
			s.AuditTimeoutMS, err = nonNegative(raw)
		case "notify.timeout":
			s.NotifyTimeout, err = time.ParseDuration(raw)
		case "region":
			s.Region = raw
		default:
			err = fmt.Errorf("unknown setting")
		}
		if err != nil {
			return Settings{}, fmt.Errorf("config: %s: %w", key, err)
		}
	}
	return s, nil
}

func nonNegative(raw string) (int, error) {
	n, err := strconv.Atoi(raw)
	if err != nil {
		return 0, err
	}
	if n < 0 {
		return 0, fmt.Errorf("negative")
	}
	return n, nil
}
