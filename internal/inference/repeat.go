package inference

import (
	"strings"

	"aos/internal/runtime"
)

// repeatGuard watches a reply's text as it streams for one non-blank line
// written runtime.ReplyRepeatLimit times in a row, blank lines between them
// not counting. A model that loops on a line (an empty tag, a placeholder) would
// otherwise write until max_tokens, and its repair call again.
type repeatGuard struct {
	partial strings.Builder
	last    string
	count   int
}

// feed takes the next piece of text and reports whether the reply has now
// repeated one line runtime.ReplyRepeatLimit times; line is that line.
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
		if line == g.last {
			g.count++
		} else {
			g.last, g.count = line, 1
		}
		if g.count >= runtime.ReplyRepeatLimit {
			return line, true
		}
	}
}

// repeatedLine reports whether a whole reply repeats one line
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
