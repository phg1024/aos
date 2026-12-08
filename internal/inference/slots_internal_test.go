package inference

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"
)

// fakeClock advances only when told to.
type fakeClock struct {
	mu  sync.Mutex
	now time.Time
}

func (c *fakeClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.now
}

func (c *fakeClock) Advance(d time.Duration) {
	c.mu.Lock()
	c.now = c.now.Add(d)
	c.mu.Unlock()
}

func waiters(l *SlotLimiter) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.waiters)
}

// waitFor polls until cond holds, failing after a second.
func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("timed out")
		}
		time.Sleep(time.Millisecond)
	}
}

func TestNilSlotLimiterAdmitsAtOnce(t *testing.T) {
	var l *SlotLimiter
	if NewSlotLimiter(0) != nil || NewSlotLimiter(-1) != nil {
		t.Fatal("a limiter for no slots")
	}
	admission, err := l.Acquire(context.Background())
	if err != nil || admission != (Admission{}) {
		t.Fatalf("%+v %v", admission, err)
	}
	l.Release(3)
	if l.Slots() != 0 {
		t.Fatal("slots")
	}
}

// One slot: the second and third calls wait in arrival order, each is let
// in by the release of the call ahead of it, and each records how long it
// waited.
func TestSlotLimiterIsFIFOAndNamesTheReleaser(t *testing.T) {
	clock := &fakeClock{now: time.Unix(1000, 0)}
	l := NewSlotLimiter(1)
	l.now = clock.Now
	first, err := l.Acquire(context.Background())
	if err != nil || first.Queued != 0 || first.Behind != 0 || !first.limited {
		t.Fatalf("first %+v %v", first, err)
	}
	type result struct {
		name string
		a    Admission
	}
	results := make(chan result, 2)
	for i, name := range []string{"second", "third"} {
		go func() {
			a, err := l.Acquire(context.Background())
			if err != nil {
				t.Error(err)
			}
			results <- result{name, a}
		}()
		waitFor(t, func() bool { return waiters(l) == i+1 })
		clock.Advance(time.Second)
	}
	clock.Advance(3 * time.Second)
	l.Release(11)
	got := <-results
	if got.name != "second" || got.a.Behind != 11 || got.a.Queued != 5*time.Second {
		t.Fatalf("%+v", got)
	}
	clock.Advance(2 * time.Second)
	l.Release(14)
	got = <-results
	if got.name != "third" || got.a.Behind != 14 || got.a.Queued != 6*time.Second {
		t.Fatalf("%+v", got)
	}
	l.Release(17)
	if next, _ := l.Acquire(context.Background()); next.Queued != 0 || next.Behind != 0 {
		t.Fatalf("a free slot made a call wait: %+v", next)
	}
}

// Two slots admit two calls at once; the third waits.
func TestSlotLimiterCountsSlots(t *testing.T) {
	l := NewSlotLimiter(2)
	for range 2 {
		if a, err := l.Acquire(context.Background()); err != nil || a.Behind != 0 {
			t.Fatal(a, err)
		}
	}
	done := make(chan Admission)
	go func() {
		a, _ := l.Acquire(context.Background())
		done <- a
	}()
	waitFor(t, func() bool { return waiters(l) == 1 })
	l.Release(5)
	if a := <-done; a.Behind != 5 {
		t.Fatalf("%+v", a)
	}
}

// A call whose context ends while it waits leaves the queue holding no
// slot; one that ends as a slot is handed to it passes the slot on.
func TestSlotLimiterCancelledWaiterHoldsNoSlot(t *testing.T) {
	l := NewSlotLimiter(1)
	if _, err := l.Acquire(context.Background()); err != nil {
		t.Fatal(err)
	}
	cause := errors.New("budget spent")
	ctx, cancel := context.WithCancelCause(context.Background())
	done := make(chan error)
	go func() {
		_, err := l.Acquire(ctx)
		done <- err
	}()
	waitFor(t, func() bool { return waiters(l) == 1 })
	cancel(cause)
	if err := <-done; !errors.Is(err, cause) {
		t.Fatalf("err %v", err)
	}
	if waiters(l) != 0 {
		t.Fatal("the cancelled call is still queued")
	}
	l.Release(2)
	if a, err := l.Acquire(context.Background()); err != nil || a.Behind != 0 || a.Queued != 0 {
		t.Fatalf("the slot was not freed: %+v %v", a, err)
	}

	// The handover race: the slot reaches a waiter whose context has ended.
	w := &slotWaiter{admitted: make(chan int, 1)}
	l.mu.Lock()
	l.waiters = append(l.waiters, w)
	l.mu.Unlock()
	l.Release(9) // hands the held slot to w
	next := make(chan Admission)
	go func() {
		a, _ := l.Acquire(context.Background())
		next <- a
	}()
	waitFor(t, func() bool { return waiters(l) == 1 })
	l.Release(<-w.admitted) // what Acquire does when its ctx ended first
	if a := <-next; a.Behind != 9 {
		t.Fatalf("%+v", a)
	}
}
