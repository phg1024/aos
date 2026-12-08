// Package backoff computes retry delays.
package backoff

import "time"

// Policy is an exponential backoff: Base, then Base*Factor, and so on, up
// to Max.
type Policy struct {
	Base   time.Duration
	Max    time.Duration
	Factor float64
}

// Default is 100 ms doubling to 5 s.
var Default = Policy{Base: 100 * time.Millisecond, Max: 5 * time.Second, Factor: 2}

// Delay is the wait before attempt (1-based; the first attempt has none).
func (p Policy) Delay(attempt int) time.Duration {
	if attempt <= 1 {
		return 0
	}
	d := float64(p.Base)
	for i := 2; i < attempt; i++ {
		d *= p.Factor
		if time.Duration(d) >= p.Max {
			return p.Max
		}
	}
	if time.Duration(d) > p.Max {
		return p.Max
	}
	return time.Duration(d)
}

// CallTimeout is the longest a call of attempts attempts, each with the
// given per-attempt timeout, can take under p, waits included.
func CallTimeout(p Policy, perAttempt time.Duration, attempts int) time.Duration {
	total := time.Duration(0)
	for a := 1; a <= attempts; a++ {
		total += p.Delay(a) + perAttempt
	}
	return total
}
