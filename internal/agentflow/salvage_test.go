package agentflow_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"aos/internal/agentflow"
	"aos/internal/runtime"
)

// loopingCompleter answers a step with a reply the driver stopped for
// repetition: the text up to the trip and the error, as both drivers return
// them. A repair call would fail the test.
type loopingCompleter struct {
	raw   string
	calls int
}

func (c *loopingCompleter) CompleteJSON(context.Context, string, string, any) error {
	return errors.New("not used")
}

func (c *loopingCompleter) CompleteMessages(_ context.Context, _ []runtime.Message) (string, error) {
	c.calls++
	line, ok := runtime.RepeatedLine(c.raw)
	if !ok {
		return c.raw, nil
	}
	return c.raw, &runtime.UnusableReply{Reason: runtime.ReplyRepetition, Line: line}
}

const tb2Action = `{"action":{"type":"tool","tool_call":{"name":"run","args":{"command":"which R Rscript; ls -la /app","timeout":"60s"}}}}`

// The tb2-base-093 shape: one complete action, then a closing tag 28 times.
// The action is salvaged and marked so, with no repair call; the seq 12
// shape, which loops before any action, is dropped as before, as is a loop
// after two different actions, and every loop with reply_salvage off.
func TestAnActionBeforeALoopIsSalvaged(t *testing.T) {
	tb2 := "<tool_call>\n" + tb2Action + "\n" + strings.Repeat("</parameter>\n", 28) + "</function>\n</tool_call>"
	seq12 := "Wait, I must return JSON only.\nI need to stick to the required format.\n\n" + strings.Repeat("<invoke name=\"run\">\n\n</invoke>\n\n```\n\n", 30)
	other := `{"action":{"type":"exit","exit_status":{"code":0,"reason":"done","retryable":false}}}`
	two := tb2Action + "\n" + other + "\n" + strings.Repeat("</parameter>\n", 28)
	cycleInJSON := "<tool_call>\n" + tb2Action + "\n" + strings.Repeat("</parameter>\n</function>\n", 25)

	cases := []struct {
		name, raw string
		off       bool
		salvaged  bool
	}{
		{"tb2-base-093", tb2, false, true},
		{"cycle of two after the action", cycleInJSON, false, true},
		{"seq 12", seq12, false, false},
		{"two actions", two, false, false},
		{"reply_salvage off", tb2, true, false},
	}
	for _, c := range cases {
		completer := &loopingCompleter{raw: c.raw}
		backend := agentflow.PromptBackend{Completer: completer, NoReplySalvage: c.off}
		result, err := backend.Generate(context.Background(), runtime.GenerateRequest{})
		if completer.calls != 1 {
			t.Fatalf("%s: %d calls, want no repair", c.name, completer.calls)
		}
		if !c.salvaged {
			var unusable *runtime.UnusableReply
			if !errors.As(err, &unusable) || unusable.Reason != runtime.ReplyRepetition {
				t.Fatalf("%s: want the reply dropped, got %+v, %v", c.name, result, err)
			}
			continue
		}
		if err != nil || result.Salvaged != runtime.ReplyRepetition || runtime.ActionRecord(result.Action) != tb2Action {
			t.Fatalf("%s: result %+v (%s), err %v", c.name, result, runtime.ActionRecord(result.Action), err)
		}
	}
}

// RepetitionStart finds the loop's first line, not a line of it repeated in
// the text before.
func TestRepetitionStart(t *testing.T) {
	text := "x\n</parameter>\ny\n" + strings.Repeat("</parameter>\n", 20)
	start, ok := runtime.RepetitionStart(text)
	if !ok || text[:start] != "x\n</parameter>\ny\n" {
		t.Fatalf("start %d (%v): %q", start, ok, text[:start])
	}
	if _, ok := runtime.RepetitionStart(strings.Repeat("</parameter>\n", 19)); ok {
		t.Fatal("19 repeats are no loop")
	}
}
