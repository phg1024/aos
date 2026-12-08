# Context compaction on real tokens, and one retry after an over-window refusal (design note)

Status: implemented on the Mac, unit-tested with fake backends. Not yet on the node and not run live: TB2 Run 2
stays on 80fbb51 and the 4c58b42 dist until it ends. After that, Book decides on a validation run through Eval
(likely arm C on distribution-search).

## Why: seq 46

Arm C's trial seq 46 (C-r2-distribution-search) ended on a refused call, not on a compaction:

| | |
|---|---|
| window (`AOS_LLM_CONTEXT_WINDOW`) | 262,144 tokens |
| ratio (`AOS_COMPACT_RATIO`) | 0.8 |
| last answered call's prompt (ledger usage) | 261,423 tokens |
| refused call's prompt (server's count) | 262,846 tokens, 648,936 request bytes |
| bytes per token | about 2.5 (648,936 / 262,846 = 2.47) |
| compactions in the trial | 0 |

The old trigger was `window × ratio × 3` = 629,145 characters, counted over the live history alone. That is
wrong in two ways at once:

1. **The rate.** It assumed 3 characters per token. This transcript ran at about 2.5 bytes per token, so 629,145
   characters is about 255,000 tokens, not 209,715.
2. **What it counts.** The history is not the whole prompt. The system prompt (which carries the tool schemas),
   the task header, the working-memory snapshot and the archive index were all left out.

So the history stayed under its trigger while the prompt the server saw went past the window. The server then
refused the call as over the window, which is final ("model endpoint refused the call, not retried"), and the
trial ended with no compaction ever having run. The call before the refusal had already reported 261,423 prompt
tokens, 51,708 over a 209,715-token trigger. That count was in the ledger and in the meter, and nothing read it.

## 1. Trigger on real tokens

A policy built from a known window (`ContextCompactionPolicy`, used whenever `AOS_LLM_CONTEXT_WINDOW` is set) now
has a token trigger: `MaxPromptTokens = window × AOS_COMPACT_RATIO` (209,715 here). It cuts down to
`TargetPromptTokens`, which defaults to half the trigger.

At each step, before the call, the runtime estimates the prompt it is about to send (`stepCompaction` in
`internal/runtime/promptsize.go`):

- **Whole prompt.** The backend reports the size of everything it sends: system prompt with the tools, task
  header with the working-memory snapshot and archive index, and history (`runtime.PromptSizer`, implemented by
  `agentflow.PromptBackend.PromptBytes`). A backend without it is counted by its history.
- **From usage.** The last answered call's prompt tokens, as the server counted them, are kept in the session
  with that call's prompt bytes (`Session.PromptUsage`, checkpointed, so a resume or recover estimates from the
  same count). The estimate is those tokens plus the bytes added since, at that call's measured bytes per token,
  or at `ConservativeBytesPerToken` (2.0) if that is fewer. Only what was appended is estimated.
- **After a compaction** shrinks the prompt below the last counted one, the whole prompt is estimated at the
  last call's rate, capped the same way.
- **Fallback.** With no count yet (the first call, or a backend that reports no usage), every byte counts at
  2.0 bytes per token, below the 2.5 measured here, so the estimate errs high and compaction comes early.
- The drivers report the call's prompt tokens to the meter (`TokenMeter.SetPrompt`). A repair call's prompt is
  not reported: it carries the bad reply and the correction, and is not the next step's prompt.

The token trigger and target become this step's history sizes, in characters, at the same rate. The existing
machinery then runs unchanged: the turn-aligned cut, the handoff notice and its steps, the overrun bound. The
static `MaxChars` (the old 3-characters-per-token figure) still feeds `Validate`, the mail batch bound and the
TUI's model-switch notice. It no longer decides when to compact.

`memory.handoff` and `memory.compacted` events gain `prompt_estimate`, `prompt_basis` (`usage` or `fallback`),
`prompt_bytes` and `trigger_tokens`, under a token policy only.

## 2. Compact and retry once on an over-window refusal

When the server refuses a call because the prompt is over its context window, the step now forces one
compaction and sends the call again. "Over the window" is the same test `inference/failure.go` already used to
make such errors final (`overContextWindow`). Drivers expose it as `runtime.ContextOverflow` on `ChatError`,
`AnthropicError` and the ledger's `RecordedError`.

- `memory.compaction_forced` records the refusal's text and the estimate. Then `memory.compacted` follows with
  `forced: true`.
- The estimate for the cut is at least the trigger, since the prompt did not fit. The cut goes to the target,
  and at least as deep as a pending handoff's.
- **No handoff step before it.** A handoff step is a model call that shows the agent the history about to be
  archived, which is exactly the prompt the server just refused. So the forced compaction archives at once, as
  the existing step-limit and overrun paths already do. The retried call instead carries a runtime notice naming
  the archived range and segment, and telling the agent to `read_memory` it and update working memory.
- **Bounded.** At most one forced compaction per refused call. If the smaller prompt is refused again, the step
  fails as before, with the reason "model endpoint refused the call again after a forced compaction, not
  retried". If nothing can be archived (the latest turn alone is too big), the refusal stands with today's
  reason.
- Any other refusal (another 400, a bad key, a refusal stop) is not retried, as before.
- The retried call is a new model call. The ledger records it with its own `request_sha256`, after the refused
  call's start and outcome rows.

## Replay

- A run's `run.started` records the token policy (`compact_max_prompt_tokens`, `compact_target_prompt_tokens`),
  and a replay sets it up again.
- The meter's prompt tokens come from the recorded outcome's usage (the replay's `RecordedReply`), so the
  estimate, the cut and the request bytes are the same.
- A recorded over-window refusal is rebuilt as a `RecordedError` that answers `OverContextWindow` from its text,
  so the replay forces the same compaction and sends the same retry.
- A record from before this change has no token fields. It replays with the character trigger alone and no
  forced retry, as it ran.

## Tests (fake backends, no live calls)

- `internal/runtime/prompttokens_test.go`:
  - seq 46's shape: 2.5 bytes per token plus a system prompt. The character trigger reaches the window and is
    refused; the token trigger compacts with every prompt under the window.
  - System prompt and tool bytes are counted.
  - The fallback without usage is conservative.
  - Refusal → forced compaction → retry succeeds.
  - Refusal → forced compaction → still too big → final.
  - Nothing to archive → final.
  - Another 400 is not retried.
  - Prompt usage is checkpointed, under a token policy only.
  - Token-policy validation.
- `internal/agentflow`: `PromptBytes` counts the whole prompt; `run.started` records and reads back the token
  policy, and a record without it reads back as characters.
- `internal/inference`: the chat driver reports the call's prompt tokens (not a repair's), and an over-window
  400 is known as such both live and as a replay rebuilds it from the ledger; another 400 is not.
- Two older bounds tests (`TestACallFailingOnSizeGetsOut`, `TestAChangedPolicyGetsOut`) are about a request
  between the character trigger and a real window. They now pin the character policy (`charPolicy`), since the
  token trigger compacts before such a request is sent.

## Not changed

- The driver's reply-cap estimator (`inference.promptEstimator`) still counts new characters at 3 per token. It
  sizes `max_tokens` under a token budget, not compaction.
- The arms of TB2 Run 2, the node and its dist.
