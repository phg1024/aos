package runtime

import "fmt"

// The reasons an UnusableReply gives.
const (
	// ReplyMaxTokens is a reply the server cut off at the call's output limit
	// (Anthropic stop_reason max_tokens, chat-completions finish_reason length).
	ReplyMaxTokens = "max_tokens"
	// ReplyRepetition is a reply its driver stopped while streaming because it
	// had written one line ReplyRepeatLimit times in a row.
	ReplyRepetition = "repetition"
)

// ReplyRepeatLimit is how many times in a row one non-blank line may come in a
// reply before the driver stops it. An action is one JSON line, so a real reply
// never comes near it; a model stuck in a loop reaches it in a few hundred tokens
// rather than at max_tokens.
const ReplyRepeatLimit = 20

// UnusableReply is a model reply that ended before it held a whole action: cut
// off at the output limit, or stopped repeating one line. A driver returns it
// as the call's error, with the text that came, and the ledger keeps both. A
// backend never repairs one: the repair call would read the same garbage and
// cost as much again. The run drops the reply and tells the agent why with a
// runtime notice (UnusableReplyNotice), which costs the step; a second one in a
// row ends the run, retryable.
type UnusableReply struct {
	Reason string
	// Line is the repeated line, or the cycle of lines joined with " / ", for
	// ReplyRepetition.
	Line string
}

func (e *UnusableReply) Error() string {
	switch e.Reason {
	case ReplyMaxTokens:
		return "model reply cut off at the output limit (max_tokens) before it held a complete action"
	case ReplyRepetition:
		return fmt.Sprintf("model reply stopped: it repeated a line or a short cycle of lines %d times in a row: %.80q", ReplyRepeatLimit, e.Line)
	}
	return "model reply unusable: " + e.Reason
}

// UnusableReplyNotice is the runtime notice for a dropped reply. It depends on
// the reason only, so a replay writes the same history.
func UnusableReplyNotice(reason string) string {
	switch reason {
	case ReplyMaxTokens:
		return "your last reply was cut off at the output limit before it held a complete action, so it was dropped and nothing ran. " +
			"Reply with one short action. Put large content, such as a long file, over several actions: write a first part, then add the rest in further steps."
	case ReplyRepetition:
		return "your last reply repeated one line over and over and was stopped, so it was dropped and nothing ran. " +
			"Reply with exactly one action in the form the system prompt gives, and nothing else."
	}
	return "your last reply could not be used and was dropped; nothing ran. Reply with exactly one action."
}
