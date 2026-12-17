package runtime

import "strings"

// repeatCycleMax is the longest cycle of lines RepeatGuard looks for.
const repeatCycleMax = 8

// RepeatGuard watches a reply's text as it streams for a loop: a cycle of 1 to
// repeatCycleMax non-blank lines written ReplyRepeatLimit times in a row, blank
// lines between them not counting. One line repeated is a cycle of one;
// `<invoke name="run">`, `</invoke>` and a fence written 299 times over is a
// cycle of three. A model that loops so (an empty tag, a placeholder) would
// otherwise write until max_tokens, and its repair call again.
//
// It is cheap on the stream: per line, one comparison for each cycle length
// against the line that many lines back. A reply's action JSON keeps file
// content in escaped strings, on one line, so code with many identical lines
// (closing braces) does not reach it as lines.
type RepeatGuard struct {
	partial strings.Builder
	// offset is the bytes fed so far; lineStart where the partial line began.
	offset, lineStart int
	// recent holds the last non-blank lines, newest last, and starts their
	// offsets: repeatCycleMax*ReplyRepeatLimit of them, the longest loop.
	recent []string
	starts []int
	// run[p-1] counts the lines in a row equal to the line p lines before them.
	run [repeatCycleMax]int
	// loopStart is the offset of the loop's first line, once tripped.
	loopStart int
}

// Feed takes the next piece of text and reports whether the reply has now
// repeated a cycle of lines ReplyRepeatLimit times; line is the cycle, its
// lines joined with " / ".
func (g *RepeatGuard) Feed(text string) (line string, tripped bool) {
	for {
		i := strings.IndexByte(text, '\n')
		if i < 0 {
			g.partial.WriteString(text)
			g.offset += len(text)
			return "", false
		}
		g.partial.WriteString(text[:i])
		g.offset += i + 1
		text = text[i+1:]
		line, start := strings.TrimSpace(g.partial.String()), g.lineStart
		g.partial.Reset()
		g.lineStart = g.offset
		if line == "" {
			continue
		}
		if cycle, ok := g.add(line, start); ok {
			return cycle, true
		}
	}
}

// add takes one non-blank line and reports a cycle it completes, if any.
func (g *RepeatGuard) add(line string, start int) (string, bool) {
	for p := 1; p <= repeatCycleMax; p++ {
		if p <= len(g.recent) && g.recent[len(g.recent)-p] == line {
			g.run[p-1]++
		} else {
			g.run[p-1] = 0
		}
	}
	g.recent, g.starts = append(g.recent, line), append(g.starts, start)
	if keep := repeatCycleMax * ReplyRepeatLimit; len(g.recent) > keep {
		g.recent, g.starts = g.recent[len(g.recent)-keep:], g.starts[len(g.starts)-keep:]
	}
	for p := 1; p <= repeatCycleMax; p++ {
		// The last p*limit lines are one cycle of p, limit times over.
		if g.run[p-1] >= p*(ReplyRepeatLimit-1) {
			g.loopStart = g.starts[len(g.starts)-p*ReplyRepeatLimit]
			return strings.Join(g.recent[len(g.recent)-p:], " / "), true
		}
	}
	return "", false
}

// RepeatedLine reports whether a whole reply repeats a cycle of lines
// ReplyRepeatLimit times in a row: the guard for a reply that was not
// streamed. The last line counts even without a newline after it.
func RepeatedLine(text string) (string, bool) {
	var guard RepeatGuard
	return guard.Feed(text + "\n")
}

// RepetitionStart is where the loop in text begins: the offset of the first
// line of its first cycle. ok is false if text holds no loop.
func RepetitionStart(text string) (start int, ok bool) {
	var guard RepeatGuard
	if _, ok := guard.Feed(text + "\n"); !ok {
		return 0, false
	}
	return guard.loopStart, true
}
