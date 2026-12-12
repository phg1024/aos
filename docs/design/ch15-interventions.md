# Two Ch 15 interventions: overlapping the Part 2 gate's prepares, and shaping reasoning (design note)

Status: proposal, no code beyond the read-only probe in `bench/ch15-interventions/`. Book decides from this note.
Runs go through Eval, as Ray jobs on the campaign card, with AOS at one pinned commit of main (61cc4f6 or later),
the same for every arm. No paid API. Nothing here reads hidden/ or scores/; the profiler reads only the kernel
log, the trace and the model-call ledger.

## 1. Overlap the Ch 13 Part 2 gate's prepares

### 1.1 What the gate's time is made of

The figures come from the Ch 15 profiles of p2hq-c1 and p2hq-c2 (`reports/ch15-profiler/node/ch13/p2hq-c*/*/trace.json`).
AOS records a `gate_check` trace after each check (agentflow/gatecheck.go), and the profiler keeps it as a "gate"
mark. Marks come in spec order (make_workflow.CHECKS), so the gap between consecutive marks is one check's
duration. 16 of the 20 rounds reached the gate; the other 4 have no gate span.

| check | median | min–max | share of gate |
|---|---|---|---|
| archive, recordcheck, purity | 0.4 s | | 0% |
| build | 21 s | 21–24 | 1% |
| prepare-lego | 218 s | 215–220 | 9% |
| prepare-ficus | 298 s | 295–300 | 12% |
| prepare-ship | 116 s | 114–116 | 5% |
| prepare-drums | 228 s | 226–232 | 9% |
| **four prepares** | **860 s (14.3 min)** | | **34%** |
| renderqual | 938 s | 917–951 | 37.5% |
| speed | 680 s | 674–689 | 27% |
| gate | 2499 s (41.7 min) | 41.3–42.1 min | 100% |

So the 42 minutes is the whole gate. The four serial prepares are 14.3 of those minutes. renderqual is the
largest single check.

The prepare times are the same in every round of both campaigns, to within 2%, and each is far under the
3600 s budget. So in none of these rounds did the candidate's prepare re-fit for its budget. The check's time is
almost all trusted-harness work and the child's setup.

### 1.2 Stages of one prepare check, by what they use

These come from reference/prepare.py, preparechild.py, childrun.py and artifact.py.

| stage | process | uses |
|---|---|---|
| `freeze`, `frozen_inputs`: load the mesh .npz, sha256 of mesh and model | parent | CPU, disk read |
| `build.verify`: the build is this candidate's | parent | CPU, disk read |
| child setup: import torch and the candidate, CUDA context, model uploaded | child | CPU, then card (context, upload) |
| `tetcand.prepare(model)` and `cuda.synchronize` | child | card (and CPU), about 0 s here (inferred) |
| `artifact.save` | child | CPU, disk write |
| `artifact.check`: face neighbours, `np.unique` ×2, signed volumes, overlap test | parent | CPU, single process (numpy) |
| `artifact.resave` to `--out`, `check` again, `read_only`, `tree_hash` | parent | disk write/read, CPU |

The split between parent and child is not in the profile. It is in each gate report the round kept,
`verification/gate/prepare-<scene>.json`, under `prepare_seconds` (the prepare call alone) and `prepare.seconds`
(the child's whole life). Those reports hold no quality numbers. **Ask Eval for these two fields from every
p2hq-c1/c2 round's four prepare reports.** The check's duration minus `prepare.seconds` is the parent's CPU and
disk work. The 1.4 estimate below waits on these numbers.

### 1.3 What is independent, and what overlap one card allows

The four scenes' prepares have no data dependence. Each reads the frozen inputs, the archived candidate and the
build, and writes only its own `--out` and its own temporary directory. renderqual and speed need all four.

Running the four prepare checks side by side on the card is **not** possible without changing the gate's verdicts:

- **The idle-card rule.** Each child is watched by `memcap.Watch`, and `childrun.classify` reports any foreign
  compute process during the child's life as infrastructure ("card busy: compute process ... beside the child").
  `outcome.py` turns that into a rerun. Four concurrent children each see the other three, so every prepare
  would be refused. The rule is load-bearing: the 8,000 MiB cap is measured per child on an idle card.
- **Memory.** Four children, each allowed up to 8,000 MiB, do not fit one card.
- **Time-bounded prepares.** A prepare that re-fits until `model["seconds"]` gets less done on a shared card, so
  its artifact differs. Sharing the card breaks equality for any time-bounded prepare.
- **The leftover sweep.** `Piped.finish` kills every live descendant of its process (`fitrun.descendants`). Two
  prepares inside one process would kill each other's children. Each prepare needs its own process.

What can overlap: the CPU and disk stages, which are parent work plus the child's import and save, with each
other and with the one child that holds the card.

### 1.4 Proposal: a pipelined prepare, one child on the card at a time

Harness-only; AOS is unchanged.

1. **A card lock in `childrun.Piped`.**
   - If `AOS_TET_CARD_LOCK` names a file, `Piped.__init__` takes an exclusive `flock` on it before `Popen`, and
     `finish` releases it after the child is reaped and the memcap watch has stopped.
   - At most one prepare child is on the card at any time, so the idle-card rule, the memory cap and the budget
     mean what they mean today.
   - The lock is taken before `child.start`, so `SETUP_SECONDS`, the budget and `prepare_seconds` are measured as
     they are now.
   - With the variable unset, nothing changes, so renderqual, bench and agents' runs are untouched.
2. **One gate check, `prepare` (`reference/prepare_all.py`), in place of the four `prepare-<scene>` checks.**
   - It starts four `prepare.py` processes at once with the CLI unchanged: each its own subreaper, its own
     `--out` and its own `--report verification/gate/prepare-<scene>.json`, all sharing one lock file in the gate
     directory.
   - It waits for all four and prints `{"check": "prepare", "passed", "scenes": {name: {"report", "report_sha256",
     "passed", "reason", "infrastructure"}}}`. It exits 0 only if all four passed.
   - The per-scene reports are byte-for-byte the form they are today. renderqual's and speed's `--prepared`
     arguments are unchanged.
3. **Consumers.**
   - make_workflow.CHECKS gets one check. Its timeout is 4 × PREPARE_CHECK_SECONDS, so the round limit is
     unchanged: the card sections are still serial in the worst case.
   - `outcome.py` reads the four reports through the combined report and holds each to its `report_sha256`.
   - `regate.py` prepares nothing (it judges kept artifacts), so it needs only the check-name change.
   - The ledger is unaffected.
4. **New campaigns only.** reference/ is the trusted package a campaign freezes, so this goes into the next freeze
   and not into a running campaign. The tests:
   - two fake children holding the lock never overlap;
   - with the variable unset, the bytes are as before;
   - the combined report;
   - outcome.py's reading of it.

What it can save is bounded by the stage split from 1.2. Let C be each scene's child time and P each scene's
parent time. The pipelined wall is about max(the longest single scene, ΣC plus the last scene's P), against
Σ(C + P) = 860 s serially.

- If the child holds about a third of each check (ΣC ≈ 290 s), the prepares take about 350–450 s: a saving of
  7–8 minutes, about 18% of the gate and 7% of a 1 h 50 min round.
- If the child holds most of it, the saving is small, and the measurement's first step (1.6) stops the work.

An AOS-side alternative, gate checks declared in parallel groups, is broader, would still need the card lock, and
is not needed for this.

### 1.5 Contention to measure (Ch 13 has no cardwatch records)

- **Card.** A cardwatch sampler at 1 Hz through both modes, recording the compute processes on the card, memory
  used and utilization. In pipelined mode, the maximum number of compute processes must be 1 at every sample; that
  checks the lock.
- **CPU and RAM.** `nproc`, and a /proc sampler at 1 Hz for per-process RSS and CPU. Four parents each hold a
  scene's mesh and the numpy sort and overlap arrays, so a RAM peak is the main risk on a small node.
- **Disk.** Bytes written and read (four resaves and hashes), from /proc/<pid>/io.
- **Stage times.** For the measurement only: with `AOS_TET_STAGE_TIMES` set, prepare.py writes
  `<report>.stages.json` (start and end of each stage in 1.2) beside the report, never into it.

### 1.6 Equality, and the measurement

**Equality.** The two modes are equal on a candidate if and only if all of the following hold:
- each `prepare-<scene>.json` is identical once the timing fields are removed (`prepare_seconds`, `prepare.seconds`
  and the memcap samples and peak, which move with allocator timing);
- `artifact_sha256` is identical;
- `passed`, `reason` and `infrastructure` are identical.

renderqual and speed take only the artifact directories, held to their hashes, so identical artifacts mean
identical inputs downstream. renderqual is not re-run: its fresh poses differ on every invocation anyway, and its
gate form would print hidden scenes' numbers. Book reads any quality numbers itself.

Equality is required only where serial repeats itself. Each candidate is run serially at least twice. If two
serial runs give different artifacts (a time-bounded or nondeterministic prepare), that candidate shows only that
the pipeline cannot be held to equality for such a prepare. That is recorded, not counted as a failure.

**Inputs.** Three kept candidates by tree hash (Book picks): the campaign's start (start2), p2hq-c1's best and
p2hq-c2's best. If any p2hq candidate did a prepare with real fixed work, include it as a fourth. Each candidate
is archived and built once (`build.py`, 21 s); both modes use that build, since a report binds to the build's hash.

**Runs.** One Ray job on the campaign card, pinned by UUID, in a quiet window:

1. **Step 0 (about 15 min).** One serial run of one candidate with stage times. If the children's share of the
   860 s is above about 80%, stop here and report: the pipeline would save under 3 minutes.
2. **Then, per candidate,** six runs in the order S P P S S P, each into fresh directories, with cardwatch and the
   /proc sampler throughout.

**Expected time.**
- Serial: about 860 s per run.
- Pipelined: an estimated 350–600 s.
- Per candidate: about 3 × 14.3 + 3 × 8 ≈ 67 min. Three candidates plus step 0: **about 3.7 h wall**.
- Card busy only in the child sections, which is the unknown share of the 860 s; the card is held for the job
  either way.

**Report.** Per run:
- the prepare phase's wall time;
- the four reports with timing fields removed, and their artifact hashes;
- stage times;
- the cardwatch maximum of compute processes;
- peak RSS and CPU.

Per candidate:
- equality, serial against serial and serial against pipelined;
- median, min and max wall time for each mode.

### 1.7 Bigger, later

renderqual (938 s) is serial over scenes. Each scene runs card children (the candidate's frames, then the
reference's) followed by CPU scoring (PSNR, SSIM, the photos). Scoring one scene can overlap the next scene's
children under the same lock, with the same equality test (renderqual with a pinned `--seed`, outside the gate's
form). That is a separate change after this one shows the lock works.

speed (680 s) times frames and must stay alone on the card with the CPU quiet. Do not overlap it.

## 2. Shape reasoning and completion tokens client-side

### 2.1 What AOS sends today

- **Run-wide knobs only.**
  - `AOS_LLM_MAX_TOKENS` is sent as `max_tokens`. AOS lowers it per call to fit the context (`replyCap`).
  - `AOS_LLM_THINKING_BUDGET` is sent as `reasoning_budget_tokens`. The comment in inference/vllm.go says it is
    "for llama.cpp-style servers such as Strata".
  - Profiles can set both (`sampling.max_tokens`, `sampling.thinking_budget`).
  - run.started records `thinking_budget` (cmd/aos/record.go). Each call's `RequestParams` records the field, and
    replay sends it again.
- **What the campaigns set.**
  - The Ch 13 campaign sends `THINKING_BUDGET=2048` and `MAX_TOKENS=12000` (tet-campaign/campaign/campaign.sh:123).
  - The Ch 12 harness defaults to 2048 and 8192 (bench/harbor/aos_agent.py).
  - The Ch 14 campaign script sets neither. Eval can confirm from run.started's `thinking_budget`.
- **Reasoning text.** AOS reads `message.reasoning_content`, `reasoning` or `thinking`, records it and never parses
  it. The profiler's reasoning share comes from those characters.

**The open question that matters first.** If gpu-node Strata is vLLM, it is unlikely to know
`reasoning_budget_tokens`. vLLM's OpenAI server ignores unknown fields, and only its own log says so. In that case
the "2048 budget" in Ch 12 and Ch 13 has been inert, and their reasoning was never bounded.

The Ch 12 default model id (an unsloth GGUF quant) points to llama.cpp, at least for the local Strata. The probe
settles it in its first three requests and its `reasoning_budget_tokens-64` call.

### 2.2 The probe (for Eval to run)

`bench/ch15-interventions/reasoning_probe.py`: standard library only. It is tested against a fake server
(`test_reasoning_probe.py`), which checks two things: every body is the baseline plus exactly one knob, and the
key appears only in the Authorization header, never in output.

```
python3 -I bench/ch15-interventions/reasoning_probe.py --base-url "$AOS_LLM_BASE_URL" --model "$AOS_LLM_MODEL" \
  --key-file "$AOS_LLM_KEY_FILE" --out probe.jsonl
```

`--dry-run` prints the ten bodies and sends nothing. The probe makes 13 requests: three GETs that cost no tokens
(`/v1/models`, `/version` for vLLM, `/props` for llama.cpp) and ten non-streamed completions. Each completion uses
temperature 0.6, top_p 0.95 and max_tokens ≤ 4096, at most a few minutes in all.

| call | knob alone | what it shows |
|---|---|---|
| base-a, base-b | none | the reasoning length and its spread |
| reasoning_budget_tokens-64 | `reasoning_budget_tokens: 64` | whether the field AOS sends today does anything |
| thinking_token_budget-64 | `thinking_token_budget: 64` | a budget field newer vLLM versions may accept |
| enable_thinking-false | `chat_template_kwargs: {"enable_thinking": false}` | the Qwen chat template's switch |
| no_think-suffix | " /no_think" appended to the user turn | Qwen's in-prompt soft switch |
| reasoning_effort-low | `reasoning_effort: "low"` | the OpenAI-style field |
| max_tokens-256 | `max_tokens: 256` | what a hard cap does mid-thinking (finish_reason, empty content?) |
| action-base, action-enable_thinking-false | none, then the switch, on an AOS-shaped JSON action turn | whether the reply format holds without thinking |

For each call, `probe.jsonl` records:
- status and finish_reason;
- prompt and completion tokens, and `completion_tokens_details` if sent;
- `reasoning_chars`, and whether a `<think>` tag leaked into the content;
- the content's length and first 120 characters;
- `action_json_ok` for the two action calls;
- seconds.

**Reading it.**
- A knob **works** if the call got status 200 and its `reasoning_chars` is under a quarter of the smaller
  baseline, or 0 for an off switch.
- It is **ignored** if `reasoning_chars` falls within the baselines' range.
- It is **unsupported** if the call errors.

### 2.3 Where the knob goes in AOS

- **Per-agent spec setting, off by default.** `AgentSpec.Reasoning`, json `"reasoning"`, omitempty:
  `{"mode": "off" | "budget", "budget_tokens": N}`. Absent means exactly today's bytes, including whatever
  run-wide setting the run has.
  - The mapping to request fields is the one the probe proved on this server, and only that one: `off` sends
    `chat_template_kwargs.enable_thinking=false`, and `budget` sends the budget field that worked.
  - If no budget field works, Validate refuses `budget` rather than send a field the server ignores. The same
    argument suggests a later cleanup: AOS_LLM_THINKING_BUDGET could warn when the server is known to ignore it.
- **Per call, not per backend.** Today `Sampling` is fixed per backend. The agent's PromptBackend passes its
  setting with each call, as a request option. The call ledger's `RequestParams` gains `chat_template_kwargs` and
  the budget field, so replay sends identical bytes; replay already holds each recorded body to the one it sends.
- **Recorded.**
  - run.started gets `reasoning=v1`, and only when some agent sets it.
  - The spec, which run.started already hashes and stores, carries each agent's setting, so replay needs nothing
    else.
  - A frozen probe arm sets nothing and so stays byte-identical.
- **Profiler attribution.**
  - The model section groups calls by agent × reasoning setting, read from each call's recorded params.
  - For each group: calls, completion tokens, reasoning characters per call, median and p90 wall time, and the
    fixed, prefill and decode fit.
  - The critical-path table splits `model.call` by setting.
  - The run summary adds malformed replies per 100 calls and calls per process, which catch the risks in 2.5.

### 2.4 Workload

I agree with Book's lean. A Ch 12 Terminal-Bench subset comes first; a Ch 14-style round pair follows only if
the subset shows a gain.

**Tasks.** Take the Ch 12 tb2 base tasks (16 tasks × 3 trials, profiled in
`reports/ch15-profiler/node/ch12`). Keep those that are short, model-bound (model ≥ 80% of the critical path) and
never hit the 14 m 39 s cap in any trial:

- fix-git, vulnerable-secret, log-summary-date-ranges, prove-plus-comm and distribution-search (under 4 min);
- break-filter-js-from-html and polyglot-c-py (2–8 min);
- regex-log and headless-terminal (5–14 min).

That is **9 tasks**, about 33 min per pass at Ch 12's trial times. Dropped:
- the capped tasks: make-doom, gpt2-codegolf, adaptive-rejection-sampler;
- the long ones: corewars, mailman, protein-assembly;
- feal-linear-cryptanalysis: one trial was only 28% model time.

Using the Ch 12 pass record, which I did not read, Book or Eval should drop any task that failed in all three
trials: it cannot show a quality loss. Keep the always-pass tasks: they can.

**Arms.** All on the same binary and server; only the knob differs.
- **A:** as Ch 12 ran, with its run-wide settings as its run.started records them.
- **B:** a budget of 512 tokens, if a budget field works.
- **C:** no thinking, if the switch works.

If no budget field works, run A and C only. `max_tokens` alone is not an arm: it truncates rather than shapes.

**Size and order.**
- k = 5 repeats: 9 × 5 × 3 = 135 trials.
- Within each repeat, the tasks go in a fixed shuffled order, and the arm order rotates per task (ABC, BCA, CAB)
  to spread drift.
- Run at Ch 12's concurrency, the same in every arm. Prefer 1, so batching on the server does not blur
  per-call latency.

**Expected wall.**
- Arm A: about 2.75 h (5 × 33 min).
- Arms B and C: an estimated 60–80% of that if the knob works.
- **About 6–8 h** in all, on the campaign card.

**Measures.**
- **Speed (primary).** Per-trial wall time and model time on the critical path, paired by task: the median over
  tasks of the arm/A ratio, with a bootstrap interval over tasks.
- **Tokens.** Completion tokens per trial, reasoning characters per call, calls per trial.
- **Quality.** Pass rate per arm at the trial level, and at the task level by majority of the 5 repeats; malformed
  replies and tool-argument errors per 100 calls.
- **Proposed rule.** An arm wins if:
  - its median wall ratio is ≤ 0.8;
  - its trial-level pass rate is no more than 5 points below A's;
  - no task goes from a majority pass to a majority fail.

  With 45 trials per arm this screen only catches a large quality loss, about 20 points. That is why a winning arm
  goes on to the Ch 14 round pair (A against the winner, same scenario, judged by the gate's verdict) before
  anyone adopts it.

### 2.5 Risks

- **Quality loss.** Shorter or no reasoning gives worse plans. The pass rates show it, and B is the middle ground.
- **More steps making up for less thinking.** Fewer tokens per call but more calls. The arbiter is wall time per
  trial and completion tokens per trial, not tokens per call. Report calls per trial.
- **Format errors without thinking.** Malformed JSON actions or wrong tool arguments. AOS's malformed-reply
  handling retries them, which adds steps. Count them per arm; the probe's `action_json_ok` gives an early read.
- **Truncation.** A budget that the server enforces by cutting, or a `max_tokens` reached mid-thinking, can leave
  empty content (finish_reason `length`), which AOS counts as malformed. The probe's `max_tokens-256` call shows
  what this server does.
- **A thinking-only model.** If the served model always thinks, `enable_thinking` may be ignored. The probe shows
  it, and then arm C does not exist.
- **The prompt cache.** Turning thinking off changes how the chat template renders the history, so cache hit
  rates differ between arms. They stay consistent within an arm. Report the cache hit rate per arm, since it
  moves prefill time.
