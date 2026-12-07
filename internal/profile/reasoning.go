package profile

import (
	"strings"
	"unicode/utf8"
)

// ReasoningSplit splits completion tokens into reasoning and visible
// output. A call whose server counted its reasoning (reasoning_tokens) is
// taken at that count. Otherwise, where the call kept its reasoning text
// (a reasoning field, or <think> in the reply), its completion is split by
// the share of characters that are reasoning: an estimate, which assumes
// reasoning and reply take as many characters per token. A call with
// neither is not counted.
type ReasoningSplit struct {
	// Calls are the finished, error-free calls split; Counted of them by
	// the server's count, Estimated by characters.
	Calls     int `json:"calls"`
	Counted   int `json:"counted"`
	Estimated int `json:"estimated"`
	// CompletionTokens are those calls' completion tokens, ReasoningTokens
	// the part that is reasoning, and Share the ratio.
	CompletionTokens int     `json:"completion_tokens"`
	ReasoningTokens  int     `json:"reasoning_tokens"`
	Share            float64 `json:"reasoning_share"`
	// ReasoningS is the decode time the fit puts on those reasoning tokens
	// (c × ReasoningTokens), where there is a fit with no caveat.
	ReasoningS float64 `json:"reasoning_decode_s,omitempty"`
}

// reasoningArgs puts what a call's outcome shows of its reasoning into its
// activity's args: the server's count, and the characters of reasoning
// and of reply where the call kept its reasoning text.
func reasoningArgs(args map[string]any, c CallRecord) {
	if c.ReasoningTokens != nil {
		args["reasoning_tokens"] = *c.ReasoningTokens
	}
	reasoning, reply := utf8.RuneCountInString(c.Reasoning), 0
	thought, visible := splitThink(c.Response)
	reasoning += utf8.RuneCountInString(thought)
	reply = utf8.RuneCountInString(visible)
	if reasoning > 0 {
		args["reasoning_chars"] = reasoning
		args["reply_chars"] = reply
	}
}

// reasoningSetting is the reasoning setting a call was sent with, from its
// start line: "off", "budget N", or "" for one sent without a setting.
func reasoningSetting(c CallRecord) string {
	return c.ReasoningSetting
}

// splitThink takes the <think>…</think> blocks out of a reply that carries
// its reasoning inline. An unclosed block runs to the end.
func splitThink(response string) (thought, visible string) {
	var t, v strings.Builder
	rest := response
	for {
		open := strings.Index(rest, "<think>")
		if open < 0 {
			v.WriteString(rest)
			break
		}
		v.WriteString(rest[:open])
		rest = rest[open+len("<think>"):]
		end := strings.Index(rest, "</think>")
		if end < 0 {
			t.WriteString(rest)
			break
		}
		t.WriteString(rest[:end])
		rest = rest[end+len("</think>"):]
	}
	return t.String(), v.String()
}

// reasoningOf is a call's reasoning tokens, and whether it was counted or
// estimated; ok is false where nothing tells.
func reasoningOf(c tokenCall) (tokens int, counted, ok bool) {
	if c.reasoning >= 0 {
		return min(c.reasoning, c.completion), true, true
	}
	if c.reasoningChars > 0 {
		share := float64(c.reasoningChars) / float64(c.reasoningChars+c.replyChars)
		return int(float64(c.completion)*share + 0.5), false, true
	}
	return 0, false, false
}

func reasoningSplit(calls []tokenCall, fit *Fit) *ReasoningSplit {
	r := &ReasoningSplit{}
	for _, c := range calls {
		tokens, counted, ok := reasoningOf(c)
		if !ok {
			continue
		}
		r.Calls++
		if counted {
			r.Counted++
		} else {
			r.Estimated++
		}
		r.CompletionTokens += c.completion
		r.ReasoningTokens += tokens
	}
	if r.Calls == 0 {
		return nil
	}
	r.Share = round3(ratio(float64(r.ReasoningTokens), float64(r.CompletionTokens)))
	if fit != nil && fit.Caveat == "" && fit.C > 0 {
		r.ReasoningS = round3(fit.C * float64(r.ReasoningTokens))
	}
	return r
}
