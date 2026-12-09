package runtime_test

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"

	"aos/internal/runtime"
)

// Concurrent takers get exactly the pool's steps, each a distinct count.
func TestStepPoolTakesExactlyItsLimit(t *testing.T) {
	pool := runtime.NewStepPool(40, 3)
	var ok atomic.Int64
	seen := sync.Map{}
	var wg sync.WaitGroup
	for range 100 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if used, took := pool.Take(); took {
				ok.Add(1)
				if _, dup := seen.LoadOrStore(used, true); dup {
					t.Errorf("count %d given twice", used)
				}
			}
		}()
	}
	wg.Wait()
	if ok.Load() != 37 || pool.Used() != 40 {
		t.Fatalf("took %d, used %d", ok.Load(), pool.Used())
	}
	if used, took := pool.Take(); took || used != 40 {
		t.Fatalf("an empty pool gave a step: %d %t", used, took)
	}
	ctx := runtime.WithStepPool(context.Background(), pool)
	if runtime.StepPoolFrom(ctx) != pool || runtime.StepPoolFrom(context.Background()) != nil {
		t.Fatal("pool not carried by the context")
	}
}
