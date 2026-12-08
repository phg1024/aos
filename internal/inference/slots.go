package inference

import (
	"context"
	"sync"
	"time"
)

// SlotsEnv names the variable that turns the slot limiter on: a positive
// count of model calls a backend may have in flight at once
// (AOS_LLM_SLOTS). Unset, there is no limiter, and the ledger records no
// queue fields.
const SlotsEnv = "AOS_LLM_SLOTS"

// SlotLimiter holds a backend's slots: a model call takes one before it is
// sent and gives it back when its reply is read or it fails. Calls wait in
// arrival order. Set to the server's own slot count, the wait happens here,
// where it is measured, rather than inside the server, where it would be
// counted as the call's latency.
//
// A nil *SlotLimiter admits every call at once and records nothing.
type SlotLimiter struct {
	slots int
	now   func() time.Time

	mu      sync.Mutex
	busy    int
	waiters []*slotWaiter
}

type slotWaiter struct {
	// admitted receives the ledger seq of the call whose release handed
	// over the slot (0 where that call wrote no start line).
	admitted chan int
}

// Admission is how a call got its slot. Queued is the time from asking to
// holding it; Behind is the seq of the call whose release let it in, 0 when
// a slot was free.
type Admission struct {
	Queued time.Duration
	Behind int
	// limited is whether a limiter admitted the call; the ledger records
	// the queue fields only then.
	limited bool
}

// NewSlotLimiter returns a limiter with slots slots, or nil (no limit) for
// slots <= 0.
func NewSlotLimiter(slots int) *SlotLimiter {
	if slots <= 0 {
		return nil
	}
	return &SlotLimiter{slots: slots, now: time.Now}
}

// Slots is the limiter's slot count, 0 for none.
func (l *SlotLimiter) Slots() int {
	if l == nil {
		return 0
	}
	return l.slots
}

// Acquire waits for a slot. It fails only when ctx ends first; the call
// then holds no slot.
func (l *SlotLimiter) Acquire(ctx context.Context) (Admission, error) {
	if l == nil {
		return Admission{}, nil
	}
	asked := l.now()
	l.mu.Lock()
	if l.busy < l.slots && len(l.waiters) == 0 {
		l.busy++
		l.mu.Unlock()
		return Admission{limited: true}, nil
	}
	w := &slotWaiter{admitted: make(chan int, 1)}
	l.waiters = append(l.waiters, w)
	l.mu.Unlock()
	select {
	case behind := <-w.admitted:
		return Admission{Queued: l.now().Sub(asked), Behind: behind, limited: true}, nil
	case <-ctx.Done():
		l.mu.Lock()
		for i, other := range l.waiters {
			if other == w {
				l.waiters = append(l.waiters[:i], l.waiters[i+1:]...)
				l.mu.Unlock()
				return Admission{}, context.Cause(ctx)
			}
		}
		l.mu.Unlock()
		// A release handed the slot over as ctx ended: pass it on.
		l.Release(<-w.admitted)
		return Admission{}, context.Cause(ctx)
	}
}

// Release gives back a slot held by the call whose start line is seq,
// handing it to the longest waiter if there is one.
func (l *SlotLimiter) Release(seq int) {
	if l == nil {
		return
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.waiters) > 0 {
		next := l.waiters[0]
		l.waiters = l.waiters[1:]
		next.admitted <- seq
		return
	}
	if l.busy > 0 {
		l.busy--
	}
}

// ServerTimings is the timing a llama.cpp server reports with a reply
// (its "timings" object): prompt evaluation and generation, in tokens and
// milliseconds. The ledger records it where the slot limiter is on and the
// reply carries it; latency_ms less prompt_ms and predicted_ms is then the
// time spent outside the server's compute: the network and anything else
// the server was doing.
type ServerTimings struct {
	PromptN     int     `json:"prompt_n"`
	PromptMS    float64 `json:"prompt_ms"`
	PredictedN  int     `json:"predicted_n"`
	PredictedMS float64 `json:"predicted_ms"`
}
