package inference

import (
	"strings"

	"aos/internal/runtime"
)

// repeatCycleMax is the longest cycle of lines repeatGuard looks for.
const repeatCycleMax = 8

// repeatGuard watches a reply's text as it streams for a loop: a cycle of 1 to
// repeatCycleMax non-blank lines written runtime.ReplyRepeatLimit times in a
// row, blank lines between them not counting. One line repeated is a cycle of
// one; `<invoke name="run">`, `</invoke>` and a fence written 299 times over
// is a cycle of three. A model that loops so (an empty tag, a placeholder)
// would otherwise write until max_tokens, and its repair call again.
//
// It is cheap on the stream: per line, one comparison for each cycle length
// against the line that many lines back. A reply's action JSON keeps file
// content in escaped strings, on one line, so code with many identical
// lines (closing braces) does not reach it as lines.
type repeatGuard struct {
	partial strings.Builder
	// recent holds the last repeatCycleMax non-blank lines, newest last.
	recent []string
	// run[p-1] counts the lines in a row equal to the line p lines before them.
	run [repeatCycleMax]int
}

// feed takes the next piece of text and reports whether the reply has now
// repeated a cycle of lines runtime.ReplyRepeatLimit times; line is the
// cycle, its lines joined with " / ".
func (g *repeatGuard) feed(text string) (line string, tripped bool) {
	for {
		i := strings.IndexByte(text, '\n')
		if i < 0 {
			g.partial.WriteString(text)
			return "", false
		}
		g.partial.WriteString(text[:i])
		text = text[i+1:]
		line := strings.TrimSpace(g.partial.String())
		g.partial.Reset()
		if line == "" {
			continue
		}
		if cycle, ok := g.add(line); ok {
			return cycle, true
		}
	}
}

// add takes one non-blank line and reports a cycle it completes, if any.
func (g *repeatGuard) add(line string) (string, bool) {
	for p := 1; p <= repeatCycleMax; p++ {
		if p <= len(g.recent) && g.recent[len(g.recent)-p] == line {
			g.run[p-1]++
		} else {
			g.run[p-1] = 0
		}
	}
	g.recent = append(g.recent, line)
	if len(g.recent) > repeatCycleMax {
		g.recent = g.recent[1:]
	}
	for p := 1; p <= repeatCycleMax; p++ {
		// The last p*limit lines are one cycle of p, limit times over.
		if g.run[p-1] >= p*(runtime.ReplyRepeatLimit-1) {
			return strings.Join(g.recent[len(g.recent)-p:], " / "), true
		}
	}
	return "", false
}

// repeatedLine reports whether a whole reply repeats a cycle of lines
// runtime.ReplyRepeatLimit times in a row: the guard for a reply that was not
// streamed. The last line counts even without a newline after it.
func repeatedLine(text string) (string, bool) {
	var guard repeatGuard
	return guard.feed(text + "\n")
}

// unusableStop is the error for a finished reply's stop reason: one cut off at
// the output limit is unusable (runtime.UnusableReply); nil otherwise.
func unusableStop(stop string) error {
	switch stop {
	case "max_tokens", "length":
		return &runtime.UnusableReply{Reason: runtime.ReplyMaxTokens}
	}
	return nil
}
