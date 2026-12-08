# Ch 15 compaction validation: results

**Verdict: validated.** This is the mechanical verdict of `tb_node.py report`, set in `PLAN.md`. Of the 8
counted trials:
- one compacted: seq 4, 4 times;
- none had a context-window refusal;
- none sent a prompt of 262,144 tokens or more. The largest prompt the server counted was 213,703.

**What n = 8 shows, and what it does not.**
- It shows the mechanism works. On a trial whose prompt grew past the trigger, token-based compaction
  (75edc7d) fired, shrank the prompt to about the target, and kept the trial under the window through four
  cycles. In Run 2 the same arm and task grew to the window, and one call was refused.
- It does not measure whether compaction improves outcomes. Only one trial compacted, and it failed. The
  four distribution-search passes came from trials that never grew past about 106k tokens and never
  compacted. Their 4/5 against Run 2's 2/5 is not evidence about compaction. With n = 5 and n = 3 it is not a
  reliable reward comparison either.

Sources:
- Eval's final report (2026-12-08);
- the node's files, copied to the Mac and sha256-checked against the node;
- `tb_node.py report`, rerun on the Mac over those files, which gives the same numbers as Eval's report.

Committed in `results/`:
- `results.jsonl`, `smoke.jsonl`, `backend.jsonl`;
- `chunks.log.txt`, the driver's `chunks.log`, with the agent host redacted to `<bridge-gateway>`;
- `armcheck-all.json` and `armcheck-smoke.json`;
- `relay.jsonl`, with every `src` replaced by `<host-lan>` or `<docker-bridge>`;
- `report.json`, the `report` output;
- `seq4-context-trace.json`:
  - every model call of seq 4: time, step, prompt, cached and completion tokens, latency; no message text;
  - its memory, retry and exit events;
  - its run settings.

## Setup

The only change from Run 2's arm C is the AOS binary.

- AOS dist `v0.1.10-351-g3105714`:
  - commit `31057147…`, sha256 `877e6b5d…b77d`;
  - the driver log shows the same sha256 at the start of the smoke and of the run.
- Arm C: `--ak time_budget=strict --ak reasoning=off`, with the run-wide thinking budget of 2048.
- Context: window 262,144 and ratio 0.8. The run settings show:
  - `compact_max_prompt_tokens` 209,715 and `compact_target_prompt_tokens` 104,857;
  - the old character fields (629,145 / 314,572) are still recorded, but the token fields set the trigger;
  - `max_steps_solver` 300 and a strict time budget of 3,579 s.
- Strata `qwen3.8-flash-next-nvfp4-nvfp4` through `node_relay.py`, Harbor 0.25.0, N = 1.
- Each chunk a CPU-only Ray job. Driver and node checkout at cc3ba4d (driver b8cf311).
- Schedule sha256 `451ff90e…f095`, seed 20261208:
  - distribution-search, 5 trials;
  - regex-log as a control, 3 trials.
- Smoke: regex-log C, 11:04–11:18 PT, uncounted.
  - Wall 829.9 s, reward 0.
  - Largest prompt 100,852, no compaction.
  - armcheck `--smoke` ok: 64 of 64 calls relayed.
- Run: one chunk, 11:19–13:18 PT (1.99 h), exit 0, no stops.

## Per trial

| seq | task | reward | wall | answered calls | compactions | forced | largest prompt | refusals |
|---|---|---|---|---|---|---|---|---|
| 1 | regex-log | 1 | 458.0 s | 64 | 0 | 0 | 57,168 | 0 |
| 2 | distribution-search | 1 | 863.8 s | 59 | 0 | 0 | 81,129 | 0 |
| 3 | regex-log | 1 | 126.8 s | 17 | 0 | 0 | 13,307 | 0 |
| 4 | distribution-search | **0** | 3,215.8 s | 304 | **4** | 0 | **213,703** | 0 |
| 5 | distribution-search | 1 | 236.5 s | 21 | 0 | 0 | 21,770 | 0 |
| 6 | regex-log | 1 | 312.6 s | 42 | 0 | 0 | 44,705 | 0 |
| 7 | distribution-search | 1 | 1,295.7 s | 149 | 0 | 0 | 105,846 | 0 |
| 8 | distribution-search | 1 | 638.3 s | 60 | 0 | 0 | 77,534 | 0 |

Per task, against Run 2's arm C:

| task | here | Run 2 arm C |
|---|---|---|
| distribution-search | 4/5; mean wall 1,250 s, median 864 s; largest prompt 213,703 | 2/5; mean wall 1,759 s; largest prompt 261,423, one refusal |
| regex-log | 3/3; mean wall 299 s; largest prompt 57,168 | 3/5; mean wall 432 s; largest prompt 98,675 |

Every trial had Harbor exit 0 and no exception.

## Seq 4: four compaction cycles

The prompt grew from 3.6k to the trigger in 17 minutes. AOS then started a handoff: it noticed the agent and
gave it a step to index what was about to be archived. At the next step it archived the history up to the
notice. Each cycle repeated this.

| cycle | handoff | estimate at handoff | handoff calls (server count) | compacted | messages archived | next prompt |
|---|---|---|---|---|---|---|
| 1 | 20:00:51 | 210,874 | 211,029–211,701 | 20:01:47 | 170 | 102,456 |
| 2 | 20:12:06 | 211,181 | 211,364–213,310 | 20:12:26 | 175 | 104,338 |
| 3 | 20:22:51 | 211,543 | 211,743–213,703 | 20:23:12 | 176 | 105,534 |
| 4 | 20:33:29 | 211,447 | 211,645–213,627 | 20:33:49 | 179 | 106,198 |

Times are UTC, as in the ledger.

- **Trigger.**
  - Every handoff began on the first step whose estimate passed 209,715. The call before it was answered at
    209,025–209,723 tokens.
  - The estimate's basis was the server's usage every time (`prompt_basis: usage`).
  - Each estimate was within about 200 tokens of the next prompt the server counted. That prompt also
    carried the handoff notice.
- **Headroom.**
  - 12 calls were at or above the trigger:
    - 11 were handoff-step calls;
    - the 12th was the call just before cycle 3's handoff, at 209,723, 8 tokens over.
  - The largest, 213,703, left 48,441 tokens to the window.
  - No compaction was forced, and no call was refused.
- **Target.**
  - After each compaction, the next prompt was 102,456–106,198 tokens, against the 104,857 target.
  - Cycles 2–4 are flagged `oversized: true`. That flag compares the kept history with the per-step
    character target, which is converted at the conservative 2.0 bytes per token. The server's count shows the
    prompt landed at the token target.
- **Cost.**
  - Handoff to compaction took 55.5 s in cycle 1 and 20.6 s in each later cycle: 117 s in all.
  - The handoffs used 8 of the 300 steps.
  - Cycle 1 includes one resend after a malformed action (`backend.retry`).
- **Period.** About 10.3 minutes and 56–57 steps from about 105k back to the trigger.
- **End.**
  - Seq 4 did not run to its time budget. AOS stopped it on the 300-step limit at 20:36:44, about 53 minutes
    after its first call, with about 6 minutes of the 3,579 s budget left: `process.exited` with "step limit
    exceeded", aos exit 1.
  - Its last prompt was 130,143 tokens. Reward 0.
  - One trial cannot say whether the compactions helped or hurt it.

Run 2's seq 46, the same arm and task on the old dist, grew from the start to 261,423 tokens in 36 minutes with
no compaction. Its next call, at 262,846, was refused.

## Run integrity

- **armcheck** (after the run, over all 8 trials): ok.
  - 714 distinct request bodies, all 714 in the relay with arm C's fields.
  - 0 non-200, 0 client errors, 0 field mismatches, 0 missing, 0 context refusals.
  - The ledgers hold 716 answered calls. Two are byte-identical resends of an earlier request, after a
    malformed action: seq 4 step 107 and seq 6 step 28. armcheck counts each request body once.
  - The driver's armchecks after repeats 1–5 all passed.
- **Relay:** 784 rows, all 200.
  - 780 chat POSTs: 716 from the run and 64 from the smoke.
  - 4 host `GET /v1/models` probes, one before and one after each of the smoke and the run.
- **Backend:** the same model in all 4 probes.
- **Stops:** the watcher fired none: 0 relay 403/502, 0 host POSTs, no backend change.
