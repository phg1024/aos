package inference

import "aos/internal/runtime"

// repeatedLine is runtime.RepeatedLine.
func repeatedLine(text string) (string, bool) { return runtime.RepeatedLine(text) }

// unusableStop is the error for a finished reply's stop reason: one cut off at
// the output limit is unusable (runtime.UnusableReply); nil otherwise.
func unusableStop(stop string) error {
	switch stop {
	case "max_tokens", "length", "max_output_tokens":
		return &runtime.UnusableReply{Reason: runtime.ReplyMaxTokens}
	}
	return nil
}
