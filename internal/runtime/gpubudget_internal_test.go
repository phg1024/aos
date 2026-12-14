package runtime

import (
	"strings"
	"testing"
	"time"

	"aos/internal/capability"
)

// GPU seconds are charged up the chain, as tokens are; the tightest budget over
// the chain is what a run gets; a recovered account starts from what it used;
// and the agent is told, each step, what is left, and warned once near the end.
func TestTheGPUAccountChainAndItsNotes(t *testing.T) {
	run := NewAccount("run", capability.Budget{GPUSeconds: 100}, Usage{GPUSeconds: 40}, nil)
	parent := NewAccount("supervisor (pid-2)", capability.Budget{}, Usage{}, run)
	child := NewAccount("trainer (pid-3)", capability.Budget{GPUSeconds: 80}, Usage{}, parent)
	if budget := child.GPUBudget(); budget == nil || budget.Left != 60 || budget.Owner != "run" {
		t.Fatalf("budget %+v", budget)
	}
	child.AddGPUSeconds(25)
	if run.GPUSeconds() != 65 || parent.GPUSeconds() != 25 || child.GPUSeconds() != 25 {
		t.Fatalf("charged run %v, parent %v, child %v", run.GPUSeconds(), parent.GPUSeconds(), child.GPUSeconds())
	}
	if budget := child.GPUBudget(); budget.Left != 35 || budget.Owner != "run" {
		t.Fatalf("budget %+v", budget)
	}
	child.AddGPUSeconds(70)
	if budget := child.GPUBudget(); budget.Left != 0 || budget.Limit != 100 {
		t.Fatalf("spent %+v", budget)
	}
	if NewAccount("free", capability.Budget{}, Usage{}, nil).GPUBudget() != nil || (*Account)(nil).GPUBudget() != nil {
		t.Fatal("no budget is not nil")
	}

	session := &Session{}
	account := NewAccount("run", capability.Budget{GPUSeconds: 100}, Usage{GPUSeconds: 50}, nil)
	notes := budgetNotes(account, session, 0, poolReading{}, time.Now(), nil)
	if len(notes) != 1 || notes[0].Content != "budget gpu_seconds=100 used=50 left=50 (strict: a run on the card is cut to what is left, and runs without the card once none is)" {
		t.Fatalf("notes %+v", notes)
	}
	account.AddGPUSeconds(45)
	notes = budgetNotes(account, session, 0, poolReading{}, time.Now(), nil)
	if len(notes) != 2 || !strings.HasPrefix(notes[1].Content, "budget warning: less than 10% of the GPU budget is left.") {
		t.Fatalf("warning %+v", notes)
	}
	if notes = budgetNotes(account, session, 0, poolReading{}, time.Now(), nil); len(notes) != 1 {
		t.Fatalf("warned twice: %+v", notes)
	}
}
