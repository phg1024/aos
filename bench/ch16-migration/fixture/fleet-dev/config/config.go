// Package config holds the dev services' settings. Zero means not set.
package config

import "time"

// Settings are the tunables.
type Settings struct {
	OrdersTimeoutSec int
	OrdersAttempts   int
	ReportsTimeoutMS int
	AlertTimeout     time.Duration
}
