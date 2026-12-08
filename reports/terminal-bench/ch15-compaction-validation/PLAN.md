# Ch 15 compaction validation: arm C on the new dist (plan)

## Question

Does token-based compaction (AOS 75edc7d) fire before the context window on the trials that hit it in TB2
Run 2?

In Run 2, arm C (thinking off) on distribution-search grew its prompt toward the 262,144-token window:

| seq | Run 2 job | largest answered prompt | ending |
|---|---|---|---|
| 46 | C-r2-distribution-search | 261,423 | refused at 262,846 (context window), reward 0 |
| 69 | C-r3-distribution-search | 167,761 | reward 0, no call errors |
| 83 | C-r4-distribution-search | 247,969 | reward 0, agent exited 1 |

There were 0 `memory.compacted` events in the whole run. The old trigger counted only the history, at 3
characters per token (629,145 characters), and the prompt ran at about 2.5 bytes per token. The new trigger is
the whole prompt's tokens, estimated from the server's own count: 0.8 × 262,144 = 209,715. A refusal over the
window now gets one forced compaction and one retry. See `docs/design/context-compaction-tokens.md`.

## What changes, and what does not

The only change is the AOS binary.

- **Dist:** built on the Mac from a clean checkout of main at 3105714, which contains 75edc7d.
  `run-tb-node.sh build`, `BUILD.txt`:
  - version `v0.1.10-351-g3105714`
  - commit `310571476992547536db4e4858a9ea7ad67a7df8`
  - sha256 `877e6b5d57a476bb00242c0c5d4d2fda15bcb180d01863327d9e143b0f25b77d`

  Copy `aos-linux-amd64` and `BUILD.txt` to node scratch, for example `<scratch>/harbor-dist-compaction-val`.
  `run` and `smoke` refuse a binary whose sha256 is not `BUILD.txt`'s.
- **Arm C exactly as in Run 2:** `--ak time_budget=strict --ak reasoning=off`, with the run-wide
  `AOS_LLM_THINKING_BUDGET=2048` that `run-tb-node.sh` sets. Same armcheck expect:
  `reasoning_budget_tokens` 2048 and `chat_template_kwargs {"enable_thinking": false}`.
- **Context settings:** `AOS_LLM_CONTEXT_WINDOW` and `AOS_COMPACT_RATIO` stay unset, as in Run 2.
  `aos_agent.py` forwards its defaults, 262144 and 0.8.
- **The same as Run 2:**
  - Strata model and upstream, through `node_relay.py`;
  - Harbor 0.25.0;
  - N = 1;
  - each chunk a CPU-only Ray job (3 CPUs, 20 GiB, no GPU resources);
  - the quiet windows.
- **Driver:** `run-tb-node.sh` and `tb_node.py` at this plan's commit or later. Two things it adds over
  80fbb51:
  - each record's `context` field;
  - per-task `k`.

  Setup, relay sources and stop rules are as in `../ch15-reasoning-node/PLAN.md`.
- **Jobs dir:** a new one, for example `<scratch>/tb2-compaction-val-jobs`. The job names repeat Run 2's
  (`C-r1-regex-log`, ...), so the jobs must not share Run 2's directory.

## Schedule

`plan.json` → `schedule.json`: `tb_node.py schedule --plan plan.json --k 5 --seed 20261208`. 8 trials, all arm C.

| task | k | why |
|---|---|---|
| distribution-search | 5 | Run 2's three long trials, two past the new trigger. This is the test. |
| regex-log | 3 | Control. Its Run 2 failures were time-budget ones, with prompts far under the trigger. Compaction should rarely fire, and it must not hurt. |

Order: seq 1 regex-log, 2 distribution-search, 3 regex-log, 4–5 distribution-search, 6 regex-log, 7–8
distribution-search. `schedule.json` sha256: `451ff90ecab13d6afaad05987f9e9a94e7542e22a2a79a8a3828d8b1db7ef095`.

Smoke: `run-tb-node.sh smoke schedule.json` runs regex-log in arm C once, uncounted. Check its armcheck
(`--smoke`) and its `context` field before the run.

**Time.**
- Expected: Run 2's means give about 5 × 1,759 s + 3 × 432 s, so roughly 2.8 h.
- Worst case: 5 × 7,800 s + 3 × 2,400 s, so 12.8 h, chunked around the quiet windows by the driver.

## What each trial records

`results.jsonl` lines now carry `context` (`tb_node.trial_context`). It is read from the trial's own AOS state
after the trial ends:

| field | source |
|---|---|
| `compacted`, `compaction_forced`, `handoffs` | counts of `memory.compacted`, `memory.compaction_forced` and `memory.handoff` in `agent/aos-state/kernel/events.json` |
| `answered`, `max_prompt_tokens` | answered calls in `agent/aos-state/run/calls.jsonl`, and the largest `prompt_tokens` the server counted |
| `context_refusals`, `max_refused_prompt_tokens` | outcomes containing "request exceeds the context window", and the largest prompt their errors give |

`tb_node.py status` sums `compacted` and `compaction_forced` per arm and gives the largest prompt.

`tb_node.py report --schedule schedule.json --jobs-dir <jobs>` prints a row per trial with reward, wall and
`context`, plus the verdict.

## Success criterion (mechanical)

Over the counted trials:

- **validated**, if both hold:
  - at least one trial compacted;
  - no trial had a context-window refusal, and none sent a prompt of 262,144 tokens or more.
- **inconclusive**, if no trial was refused or reached the window, but none compacted either. This means no
  trial grew past the trigger, so the run did not test the fix. Book decides whether to add repeats.
- **failed**, otherwise.

`report` computes this verdict.

Things to read alongside the verdict:
- Each compacted trial's largest prompt against the 209,715 trigger. It may exceed the trigger by the handoff
  steps, but not the window.
- Whether any compaction was forced. A forced one means the estimate ran low; the trial still passes the
  criterion if its retry fit.

Reward and wall are reported, but n = 5 and n = 3 do not decide them. The Run 2 baselines for arm C are:
- distribution-search 2/5, mean wall 1,759 s;
- regex-log 3/5, 432 s.

## Stop rules

As in Run 2:
- the driver's armcheck after each repeat (exit 12);
- the bad-streak rule (exit 13);
- the watcher's immediate stop on a relay 403/502 or a backend model change.

A context-window refusal is not a stop. armcheck accepts it as the trial's final call, as in Run 2. It counts
against the criterion above.

## Report

Eval sends Book:
- the `report` output;
- the per-chunk `status`;
- the final armcheck.

`relay.jsonl` host rows carry the node's LAN address: redact it before committing any part of the file.
