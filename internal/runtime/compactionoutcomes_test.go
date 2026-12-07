package runtime_test

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"
	"time"

	"aos/internal/kernel"
	"aos/internal/runtime"
)

// archivedOutcomes is every abnormal run outcome refs carry, oldest first.
func archivedOutcomes(refs []runtime.MemoryRef) []runtime.ArchivedOutcome {
	var out []runtime.ArchivedOutcome
	for _, ref := range refs {
		out = append(out, ref.Outcomes...)
	}
	return out
}

// A run that exits non-zero and one that times out are tagged where their
// results enter the history, and compaction keeps both in the archive index
// with their message numbers, across later compactions and a Recover. A
// run that ends normally adds nothing. A frozen arm, or the runtime from
// before compaction_outcomes, tags nothing.
func TestCompactionKeepsAbnormalRunOutcomes(t *testing.T) {
	for _, test := range []struct {
		name   string
		set    func(*runtime.AgentRuntime)
		tagged bool
	}{
		{"compaction_outcomes", func(*runtime.AgentRuntime) {}, true},
		{"a frozen arm", func(r *runtime.AgentRuntime) { r.Recall = runtime.RecallOff() }, false},
		{"before compaction_outcomes", func(r *runtime.AgentRuntime) { r.NoCompactionOutcomes = true }, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			f := newRecoveryFixture(t)
			process := f.spawn(t)
			var refs []runtime.MemoryRef
			backend := &funcBackend{fn: func(call int, _ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
				switch call {
				case 1:
					return toolAction("run", map[string]string{"command": "exit 9"}), nil
				case 2:
					return toolAction("run", map[string]string{"command": "echo fine"}), nil
				case 3:
					return toolAction("run", map[string]string{"command": "sleep 5", "timeout": "1s"}), nil
				}
				if len(request.MemoryRefs) >= 2 && refs == nil {
					refs = request.MemoryRefs
				}
				return markedMessage(call, 1000), nil
			}}
			agent := f.runtime(backend)
			agent.MaxSteps = 40
			agent.Compaction = runtime.CompactionPolicy{MaxChars: 5000}
			test.set(agent)
			failed, err := agent.RunWithOptions(context.Background(), process.PID, []runtime.Message{{Role: "user", Content: "goal"}}, runtime.RunOptions{ContinueOnToolError: true})
			if err != nil || len(refs) < 2 || !failed.ExitStatus.Retryable || failed.ExitStatus.Checkpoint == "" {
				t.Fatalf("expected the step limit after two compactions, refs %+v, exit %+v, err %v", refs, failed.ExitStatus, err)
			}
			outcomes := archivedOutcomes(refs)
			var tagged []runtime.Message
			for _, ref := range refs {
				for _, message := range readSegment(t, f.store, ref.ArtifactID).Messages {
					if message.Outcome != nil {
						tagged = append(tagged, message)
					}
				}
			}
			if !test.tagged {
				if len(outcomes) != 0 || len(tagged) != 0 {
					t.Fatalf("outcomes %+v, tagged %+v", outcomes, tagged)
				}
				return
			}
			if len(outcomes) != 2 || len(tagged) != 2 {
				t.Fatalf("outcomes %+v, tagged %+v", outcomes, tagged)
			}
			intents := f.events(t, runtime.ToolStartedEvent)
			if len(intents) != 3 {
				t.Fatalf("intents %+v", intents)
			}
			killed, timedOut := outcomes[0], outcomes[1]
			if killed.Outcome != "exit 9" || killed.Command != "exit 9" || killed.Event != intents[0].ID || killed.PID != process.PID || !strings.HasPrefix(killed.Artifact, "art-") {
				t.Fatalf("the exit 9 run: %+v", killed)
			}
			if !strings.HasPrefix(timedOut.Outcome, "error: ") || !strings.Contains(timedOut.Outcome, "timed out") || timedOut.Command != "sleep 5" || timedOut.Event != intents[2].ID {
				t.Fatalf("the timed-out run: %+v", timedOut)
			}
			for i, message := range tagged {
				if message.Seq != outcomes[i].Seq || *message.Outcome != outcomes[i].RunFact || message.Role != "tool" {
					t.Fatalf("message %d: %+v, outcome %+v", i, message, outcomes[i])
				}
			}
			if !strings.Contains(tagged[0].Content, "exit_code:9") {
				t.Fatalf("the tag is on the wrong message: %q", tagged[0].Content)
			}

			var recovered []runtime.MemoryRef
			agent.MaxSteps = 80
			agent.Backend = &funcBackend{fn: func(call int, _ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
				if call == 1 {
					recovered = request.MemoryRefs
				}
				return exitResult("done"), nil
			}}
			if _, err := agent.Recover(context.Background(), process.PID, failed.ExitStatus.Checkpoint, nil, runtime.RunOptions{}); err != nil {
				t.Fatal(err)
			}
			if got := archivedOutcomes(recovered); !reflect.DeepEqual(got, outcomes) {
				t.Fatalf("after Recover: %+v, want %+v", got, outcomes)
			}
		})
	}
}

// A cancelled run and a run its process died in are tagged as well.
func TestCancelledAndInterruptedRunsAreTagged(t *testing.T) {
	t.Run("cancelled", func(t *testing.T) {
		f := newRecoveryFixture(t)
		process := f.spawn(t)
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		agent := f.runtime(steps(toolAction("run", map[string]string{"command": "sleep 30", "timeout": "60s"})))
		time.AfterFunc(300*time.Millisecond, cancel)
		result, err := agent.RunWithOptions(ctx, process.PID, nil, runtime.RunOptions{ContinueOnToolError: true})
		if !errors.Is(err, runtime.ErrRunCancelled) {
			t.Fatalf("expected a cancel, got %+v %v", result, err)
		}
		last := result.Session.Messages[len(result.Session.Messages)-1]
		if last.Outcome == nil || last.Outcome.Outcome != "cancelled: interrupted_by_user" || last.Outcome.Command != "sleep 30" {
			t.Fatalf("the cancelled run's message: %+v %+v", last, last.Outcome)
		}
	})
	t.Run("interrupted", func(t *testing.T) {
		f := newRecoveryFixture(t)
		process := f.spawn(t)
		result, err := f.runtime(steps(messageResult("about to run"))).RunWithOptions(context.Background(), process.PID, nil, runtime.RunOptions{StopOnAssistantMessage: true})
		if err != nil || !result.Yielded {
			t.Fatalf("park = %+v %v", result, err)
		}
		intent, err := f.kernel.RecordEvent(process.PID, runtime.ToolStartedEvent, map[string]string{"tool": "run", "target": "python train.py"})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := f.kernel.Exit(process.PID, kernel.ExitStatus{Code: 1, Reason: "orphaned", Retryable: true, Checkpoint: result.CheckpointID}); err != nil {
			t.Fatal(err)
		}
		var history []runtime.Message
		backend := &funcBackend{fn: func(call int, _ context.Context, request runtime.GenerateRequest) (runtime.GenerateResult, error) {
			if call == 1 {
				history = request.History
			}
			return exitResult("done"), nil
		}}
		if _, err := f.runtime(backend).Recover(context.Background(), process.PID, "", nil, runtime.RunOptions{}); err != nil {
			t.Fatal(err)
		}
		var note *runtime.Message
		for i := range history {
			if strings.Contains(history[i].Content, "tool_interrupted") {
				note = &history[i]
			}
		}
		if note == nil || note.Outcome == nil || note.Outcome.Event != intent.ID || note.Outcome.PID != process.PID ||
			!strings.HasPrefix(note.Outcome.Outcome, "interrupted") || note.Outcome.Command != "python train.py" {
			t.Fatalf("the interrupted run's message: %+v", note)
		}
	})
}
