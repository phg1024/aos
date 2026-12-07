# Three AOS changes from Ch 14's fault and verifier findings (design note)

Status: proposal, no code. Read against hqref @ 524abb5; the runs used fdc4d5b, and nothing below in those areas
changed between the two. Written for Book's decision.

The three changes are independent. Each sits behind its own run.started field, so a record made before it replays as
it ran. The order I recommend is in section 4.

## 0. What the code does today (the facts the designs rest on)

**Budgets** (internal/runtime/budget.go). An `Account` meters a budget, and accounts chain like cgroups. The run's
account is created in `Engine.Run` (engine.go:460) and limited by `Engine.Budget`. Each agent's account is created in
`runSteps` (runtime.go:803) and limited by its own `CapabilitySet.Budget`. Its parent is the delegator's account,
taken from ctx, so a delegate is bound by the tightest limit up its chain.
- A strict time limit becomes a ctx deadline when the run starts (runtime.go:807). When it fires, the process ends
  retryably with a final checkpoint (`budgetExit`).
- The delegator's clock runs while its delegate runs, because the delegate action is a step of the delegator.
- Steps are per process: `Usage.Steps` counts the process's own steps, and a delegate's steps never reach the
  delegator.

In ch14-b2 arm B, the round's 5400 s comes from the run-level strict budget (`aos run --time-budget
--strict-time-budget`). No agent has a seconds budget of its own. The supervisor has max_steps 80.

**Budget notes** (`budgetNotes`). Every step, the agent sees `budget time=… used=… left=…`. Once, when 10 % or less is
left, it is also told: *"budget warning: less than 10% of the time is left. Commit your best answer now: write or
submit what you have, then exit."*
- For a 5400 s run, that warning fires at 540 s left.
- b2 r4 and r5 exited with 124 s and 465 s left, so the warning had fired in both rounds before the supervisor
  exited. Its text tells the entry agent to exit. Under a required gate, that is the wrong advice when no verdict
  exists yet.
- This is a confound for change 1. Eval can check it from r4/r5's step records: when the warning arrived, and
  whether the supervisor's last turns quote it.

**gateExit** (verification.go:241). It applies only after the root exits. Under the verdict rules, a successful
entry with no fresh passing verdict becomes code 1, retryable when the verdict is stale or unverified. Nothing tells
the entry agent beforehand. A missing verdict is found only at the gate.

**What a delegator sees** (runtime.go:1401). One line:
`delegate_result agent= pid= exit_code= exit_reason= exit_retryable= summary=<the child's last assistant message> result_artifact= checkpoint=`.
Everything about what the child did is the child's own prose.

**What the kernel records about a run call** (runtime/intent.go, runtime.go:1225–1290). Every world-tool call (run,
write_file, edit_file) first records a `tool.started` event. Its fields are the event id, pid, tool, args sha256 and
`target`, the command clipped to 200 chars. Then exactly one outcome artifact names that event in its "intent"
metadata:
- `tool_result`: the `tools.Result`, with `Output.exit_code`, `Output.command`, capped stdout/stderr, `Timing`
  (exec_ms) and `Changes`;
- `tool_error`: e.g. "command execution timed out after …", or a GPU-lease refusal;
- `tool_cancelled`;
- `tool_interrupted`: the process died mid-call.

`exit_code` is `ExitError.ExitCode()`, which is -1 for a command ended by a signal. The run tool runs `/bin/sh -c`
**without pipefail** (tools/confine.go:24, sandbox_linux.go:158). So `trainrun … | tail -n 5` exits with tail's 0
whatever trainrun did, and Ch 14's task text explicitly allows a pipe to tail or head around trainrun.

**Compaction** (`compactSessionMemory`, runtime.go:1840). Under the default policy (>24 messages or >8000 chars,
keep 12), it moves the older messages to a `memory_segment` artifact. It records `memory.compacted` and appends a
`MemoryRef`. `indexedRef` (retrieval.go:126) fills that ref's index with tool-call counts and up to 6 paths
passed to read_file, write_file and edit_file. `PromptBackend.archiveIndex` (backend.go:382) renders the refs into
the task header, after the working-memory snapshot.
- Nothing about results survives in the header.
- A precedent exists for carrying a fact across compaction: `noteArchivedUnread` (outcomes.go:61) adds a line for
  each mail message archived before any model saw it.

**Gates for replay and frozen arms.**
- Each behaviour change has an `Engine.NoX` switch. run.started records `x=v1` when the switch is off (`runStarted`,
  runrecord.go). `replay.go` sets `engine.NoX = started.Data[XField] == ""`.
- Frozen probe arms are recognised by `spec.Recall.NoPromptFraming`. `attachedWord` (engine.go:582) is the model:
  new prompt text is skipped when either the switch or the frozen arm says so.
- Replay takes single-agent runs only.

## 1. Verifier reserve

**The idea.** Under a required (or best_effort) policy with a verifier, part of the time the entry agent's chain has
left is held back. Only the verifier's delegation may spend it. Everything else the entry agent starts must end
before the reserve is reached.

### How much, and how it is set
- New spec field `verification.reserve_seconds` (int), set by the workflow's author. Absent or 0, there is no
  reserve, exactly as today.
- A fallback default I would *not* take: the verifier's own `capabilities.budget.seconds`. Ch 14's evaluator has
  none, so the fallback would do nothing there. An explicit number is clearer in a record.
- Spec contract check: reserve_seconds must be ≥ 0. The verifier must be named. The reserve must be smaller than the
  run's time budget, which is checked at Run start, as `CheckCycleBudget` is, since budgets come from the run.
- Steps: the entry agent needs one step to delegate to the verifier and one to exit, so steps reserve 2. That value
  is fixed and not configurable. b2 r4/r5 were at step 40–42 of 80, so steps were not what bound them.
- Tokens: same mechanism, `reserve_tokens`, only if a run has a token budget. Ch 14 has none, so I'd leave it out of
  v1.
- For Ch 14 the number should come from the evaluator's measured passes in ch14-b2 and b2y. Eval can read each
  verifier process's span from the kernel log. The reserve is Book's number to set, not the code's.
- **Not covered: GPU seconds.** aos cannot hold back GPU seconds. The evaluator also draws on trainrun's shared
  budget file, so a GPU reserve is the bench's job: give the workers' trainrun `--budget-seconds` = round GPU minus
  an eval share. If the trainer spends the whole GPU budget, a wall-clock reserve does not help.

### Mechanism: a reserve account layered into non-verifier delegations
In `Engine.DelegateHandler` (engine.go:806), when a reserve applies and `call.AgentID` is not the verifier:
1. Read the delegator's tightest time left from the account in ctx. This needs an exported
   `runtime.TimeLeft(ctx) Limited`, a small addition to budget.go.
2. Let `available = left − reserve`.
   - If `available ≤ 0`, refuse the delegation without running it, as max_delegation_depth does today (engine.go:811).
     The result is code 1 with the reason: "delegation refused: only the verifier reserve (R s) is left; delegate to
     <verifier> or exit".
   - Otherwise, wrap ctx with `runtime.WithAccount(ctx, NewAccount("verifier reserve", Budget{Seconds: available,
     StrictTime: strict}, Usage{}, parent))`, started at once. `strict` is the strictness of the budget the reserve
     is carved from.
3. The child's `runSteps` chains its account under that layer. Everything then follows from the existing code:
   - its budget notes show `available` as its time left;
   - its strict deadline is `available`;
   - a run command still going at the line is cancelled with the ctx, as a strict budget cancels one today (a
    run's timeout is clamped only by max_run_seconds, not by the time left);
   - at the line it ends retryably with a final checkpoint, and the delegator reads a delegate_result whose reason
     names the reserve.
   - I'd make the cause a new `ErrReserveReached` that wraps `ErrTimeBudgetExceeded`, so `stop()` needs no change.
     The reason then reads "verifier reserve reached: …" rather than "time budget exceeded".
4. The verifier's delegation gets the plain ctx, so it can spend the reserve. Its own limits bind as before.

**When the entry agent spends into the reserve itself**, through its own model steps or its own run calls:
- Model steps cannot be stopped short of ending the agent. The agent is told instead. `budgetNotes` gets the reserve,
  through a `RunOptions.Reserve` func the engine sets for the entry process. Two things change:
  - Every step shows one more field on the time line: `reserve=R (held for <verifier>; delegations to other agents
    end when only the reserve is left)`.
  - The 10 % warning is replaced, under a reserve with no fresh passing verdict, by a one-time warning when `left ≤
    reserve + 60 s`: "Only the time reserved for the verifier is left. Delegate to <verifier> now; other delegations
    are refused."
  - Once a fresh passing verdict exists, the old 10 % warning and its "then exit" text come back.
- Run calls: nothing clamps a run's timeout to the time left today (only max_run_seconds). Clamping the entry
  agent's own run timeout to `available` would be a new clamp in tools/runtime.go's run case. This is optional in
  v1, since Ch 14's supervisor runs no training itself.
- Exit: no change. An entry that exits anyway is gated by gateExit as today. The reserve makes a verdict reachable;
  it does not force one. Refusing the exit once stays a separate decision, and the reserve makes it less needed.

### Interactions
- **Budget and step accounting:** unchanged. The reserve layer is a view onto the existing chain: it charges
  nothing, and the run account still meters every agent.
- **Strict vs advisory:** under an advisory time budget, the layer is advisory too. The notes still show `available`,
  but nothing is stopped.
- **gateExit:** unchanged. It still judges the verdict at the root's exit.
- **A delegation in flight when the line is reached:** the delegate is stopped at the line by its layer's deadline,
  so the entry agent always gets its turn back with the reserve intact.

### Variant: the reserve releases
Tie the reserve to the verdict instead of making it fixed:
- **A, binary release:** the reserve applies while there is no fresh passing verdict for the current work hash.
  `recordWorkHash` and the stale check already exist (workhash.go:172, verification.go).
  - After a pass, the reserve drops to 0, so the remaining time is all usable.
  - If the work changes afterwards (stale) or the verdict was a fail, it applies again, because a re-verification
    will be needed.
  - This costs one verdict lookup per delegation and per budget note. The engine can cache it, since it changes only
    at a verifier exit.
- **B, adaptive size:** after the first verifier run, the reserve becomes max(reserve_seconds/2, 1.25 × the measured
  span of the last verifier process). This is more efficient but harder to read in a record.
  - I'd do A, and log the measured span in the verdict so B can be judged from data later.

**Gate:** `Engine.NoVerifierReserve`, with run.started field `verifier_reserve=v1`. The spec field is opt-in, so no
current spec changes behaviour. Frozen probe arms don't set the field. Replay takes single-agent runs, which have no
delegation, so only the notes part could matter there; replay sets the switch from run.started as usual.

**Files and functions:**
- agentflow/spec.go: `VerificationSpec.ReserveSeconds`, plus the validation;
- agentflow/engine.go: `DelegateHandler` (layer and refusal), `Run` (run-budget check, passing the reserve to the
  entry's RunOptions);
- runtime/budget.go: `TimeLeft`, `ErrReserveReached`, `budgetNotes` (reserve field and warning);
- runtime/runtime.go: the `RunOptions.Reserve` plumbing;
- agentflow/runrecord.go: the field;
- replay/replay.go: the switch;
- framing: a new `BudgetReserve` opener, if a separate note line is preferred to the extra field.

**Tests:**
- A non-verifier delegate is stopped at left−R, retryable, with a reserve reason, and the entry still has R.
- A delegation with left ≤ R is refused without a spawn.
- The verifier's delegation is not layered and can spend R.
- The entry's notes show the reserve, and the warning text changes; it does not change without a reserve or after a
  fresh pass (variant A).
- Release and re-arm on stale or fail.
- An advisory budget stops nothing.
- A spec without the field gives byte-identical prompts. This is a golden comparison against the existing backend
  prompt tests.
- run.started has the field; replay with the field absent sets the switch.

**Size:** about 200 lines of code, plus about 350 lines of tests.

**Agent-visible text:** yes, but only under a spec that sets the reserve: the `reserve=` field on the time line, the
reserve warning that replaces the 10 % one, and the refusal reason.

## 2. Record-backed delegate results

**The idea.** Beside the child's prose summary, the delegate_result carries the runtime's own list of the child's
run calls that ended abnormally. Each entry carries its event id, so the delegator, and anyone reading the record,
can check the claim against the record.

### What the kernel already knows, and what it doesn't
It knows every run call of the child: its `tool.started` event, and its outcome artifact with exit_code, the
command, duration and the error text. All of these are keyed by the child's pid and the intent's event id.

It does **not** know trainrun's status. That lives in `<run-dir>/exit.json`, written by a bench tool, and aos never
reads it. It also cannot see through a pipe: `trainrun … | tail` exits 0, as noted in §0. So a generic rule sees:
- a trainrun call killed by the injector **only** if the call was not piped. trainrun then exits 9, "killed".
  Whether r3_ft2's call was piped is in its tool_result's Output.command; Eval can check.
- a planned trainrun timeout (exit 5) as abnormal, which is noise. b2y's trainer called exactly that "stopped by
  timeout as planned".

### Generic rule (v1, no declaration)
A child's run call is abnormal when its outcome is any of these:
- `tool_result` with exit_code ≠ 0, including -1 for a signal;
- `tool_error` (a timeout, a refusal);
- `tool_cancelled`;
- `tool_interrupted`.

Each becomes one fact: `{event, seq, command (≤120 chars, from intent.target), exit_code | error class, exec_s}`.
The engine builds the list in `DelegateHandler`, after the child returns, from the artifact store's outcome
artifacts whose creator is the child pid or one of its descendants.

### Tool-declared status (v2, recommended for Ch 14)
aos already parses the command line for `gpu_entry`, and matches trainrun.py resolved, from a read-only trusted
path. Add an optional declaration to `capability.GPUEntry`:

    "status": {"run_dir_flag": "--run-dir", "file": "exit.json", "field": "status", "normal": ["ok"]}

At the end of a run call whose line matched the entry, the run tool reads `<run-dir>/<file>` and records `field`'s
value in the Result as `Output.entry_status`. That is the field's value only, at most 32 chars.
- It does so **before the agent's next action**. Nothing of the call outlives it (the process group is killed at
  return), so what is read is what the trusted entry wrote. The agent has had no step in between to write it.
- Abnormal is then `entry_status ∉ normal`, whatever the pipe's exit code. This catches a piped killed run and lets
  a declared timeout count as normal if the bench author says so; for Ch 14 I'd keep timeout abnormal.
- This is also the piece that helps the single-agent case (ch14-a r3). The agent's own tool result then says
  `entry_status=killed` in plain words, instead of leaving it to read exit code 9 or the tail of a pipe.

### Shape and size
New field `DelegateResult.Runs` (JSON), rendered as a field after summary:

    runs=14 abnormal=2 [ev-000477 seq=63 exit=9 status=killed 124s "…/trainrun.py --run-dir …/r3_ft2 …"; ev-… ]

- At most 8 abnormal facts, newest last. Older ones are summarised as `+N earlier, see artifact <id>`. Each fact is
  ≤ 200 bytes.
- The whole field is bounded at about 1.8 KiB. The full list goes into the existing delegate_result artifact (JSON),
  which is unbounded and not shown.
- A clean child adds `runs=N abnormal=0`, about 20 bytes.
- The words "recorded by the runtime, not the agent's report" go once in the opener. The framing already
  distinguishes runtime notes.

**Gate:** `Engine.NoDelegateRuns`, with run.started `delegate_runs=v1`. It is also off for
`spec.Recall.NoPromptFraming`, as in `attachedWord`. The gpu_entry `status` declaration is opt-in by spec, and a
spec without it reads no file.

**Files and functions:**
- runtime/intent.go: a new `RunOutcome(artifact) (Fact, abnormal bool)` classifier, shared with change 3;
- agentflow/engine.go: `DelegateHandler` (collect, using `Kernel.Children` for descendants);
- runtime/runtime.go: `DelegateResult.Runs` and its rendering at runtime.go:1401;
- capability/gpuentry.go: the `Status` declaration, and its validation (the file name must be a base name);
- tools/runtime.go: reading the status file after a matched run;
- tools/confine.go: exposing the matched entry's argv, for `--run-dir`;
- runrecord.go and replay.go: the field.

**Tests:**
- Classifier table: each outcome type; exit -1, 0 and 9; a timeout tool_error.
- A child with a killed unpiped trainrun-like command is listed with its event id.
- A child whose piped command exits 0 is listed only with the declaration, as entry_status=killed.
- The status file is read at call end; a file rewritten by a later agent step does not change the recorded value.
- The 8-fact cap and the 200-byte clip.
- Descendants are included.
- The switch off, or a frozen arm, gives a byte-identical delegate_result.
- A spec without `status` never opens the file.

**Size:** v1 about 180 lines; the declaration about 120 more; tests about 400.

**Agent-visible text:** yes. Every delegator sees the new `runs=` field. Under the declaration, a run's own result
gains `entry_status=`.

## 3. Compaction keeps abnormal outcomes

**The idea.** When compaction archives a message holding an abnormal run outcome, the fact stays in the header as one
line, so the agent cannot lose it to compaction. This is what b2y's trainer lost: art-000477 and art-000482 held
the kill, and the header had only tool counts and paths.

### Where
- **At the source, not by parsing.** When the runtime appends a run's result, error or cancel message
  (runtime.go:1300, 1269, 1250), it tags the `Message` with a new `Outcome *OutcomeFact` (json omitempty). The fact
  comes from change 2's classifier, and only abnormal outcomes are tagged.
  - Tagging avoids re-parsing `run:map[...]` text, and survives checkpoints, Resume and Recover with the message.
  - `messagesDigest` covers the field. Adoption on replay is unaffected, because the replay re-tags identically.
- **indexedRef** (retrieval.go:126) collects the archived messages' tags into a new `MemoryRef.Outcomes`. It writes
  the same facts into the memory_segment artifact, as `segment.Outcomes`, so a segment carries them on its own.
- **archiveIndex** (backend.go:382) renders them in a block after the segment lines:

      Abnormal run outcomes in archived messages (recorded by the runtime, newest last):
      - msg 63 (ev-000477): exit 9, status killed, after 124 s: …/trainrun.py --run-dir …/r3_ft2 …

### Size bound
- One line per fact, ≤ 200 bytes. The 8 newest facts across all segments are shown.
- Older ones collapse to one line: `+N earlier abnormal outcomes: search_memory "exit_code" or read the segments
  named above`.
- Worst case is about 1.8 KiB added to the header, and nothing when every outcome was normal. b2y's trainer would
  have carried 1 line.

### Interaction with the archive index
- The facts are per segment, like Tools and Paths, so the header's per-segment line can add `abnormal=K`. The block
  is global and capped. The agent's own handoff index (`Index`, agent-written) is untouched.
- These lines are runtime-recorded and say so, unlike the agent index, which is "a map, not the record".
- Working memory is not touched. The agent need not have written anything for the fact to survive.
- `HeaderSizes` gets an `outcome_lines` count for the trace, as it has for the agent index.

**Gate:** `AgentRuntime.NoCompactionOutcomes`, set from `Engine.NoCompactionOutcomes`, with run.started
`compaction_outcomes=v1`. Also off for a frozen arm (`Recall.NoPromptFraming`), both for the tagging and for the
rendering, so a frozen arm's messages and segments stay byte-identical. Replay sets it from run.started.

**Files and functions:**
- runtime/runtime.go: `Message.Outcome`, tagging at the three append sites, the switch;
- runtime/retrieval.go: `indexedRef`, `MemoryRef.Outcomes`;
- runtime/runtime.go: `memorySegment.Outcomes`;
- agentflow/backend.go: `archiveIndex`, `HeaderSizes`;
- runrecord.go and replay.go: the field.

**Tests:**
- A killed run archived by compaction appears in the next prompt's header with its seq and event id.
- A normal run adds nothing, and a history with no abnormal outcome gives a byte-identical header.
- The cap at 8, with the "+N earlier" line.
- Facts survive Recover, and a second compaction keeps the earlier segment's facts.
- Adoption on replay still matches (TestAdoptionRequiresIdenticalMessages).
- A frozen arm or the switch off gives untagged messages and an unchanged header.

**Size:** about 120 lines, plus about 250 lines of tests, given change 2's classifier. Alone, add about 60 lines for
the classifier.

**Agent-visible text:** yes. A new block in the task header, present only after an abnormal outcome has been
archived.

## 4. Which first

**Change 2 first, with the gpu_entry status declaration.**

1. **It closes the gap that broke b2y.** A false fact went up the chain with nothing beside it to contradict it. That
   is the "workers do not verify themselves" principle failing at the delegation boundary. With change 2, the
   supervisor would have seen `exit=9 status=killed 124s` next to "status ok … ~1090 s", whatever the trainer
   remembered.
2. **It covers more than one finding.** Change 3 repairs the worker's memory. Change 2 makes the delegator
   independent of that memory, and its status declaration also puts "killed" in plain words in the single agent's
   own result, which is ch14-a r3's misread.
3. **The others build on it.** Its classifier is the building block change 3 reuses, so 3 becomes small right after.
4. **Change 1 is better decided after a check.** Its trigger (r4/r5) has a confound that can be checked cheaply
   first. Both exits came after the 10 % warning, whose text says "then exit". If Eval's transcripts show the
   supervisor acting on it, a one-line change to the warning under a required gate (point it at the verifier while
   no fresh verdict exists) may recover most of the loss. The reserve could then come later, with variant A.

Suggested order: 2 (with the declaration), then 3, then 1 after Eval's warning check. Each lands behind its own
field. None changes a frozen arm or a Ch 14 replay.
