# TB2 Run 2 (Ch 15, reasoning arms on the node): results

Run 2 is complete. Each of the 120 scheduled trials has a record: 8 tasks × 3 arms × 5 repeats. 118 are
counted. Seq 22 (C) and seq 25 (B) were interrupted by stops; they are recorded as interrupted and were not
rerun. The final armcheck over all five repeats, on 80fbb51, is ok.

Sources:
- Eval's final report (2026-12-08);
- the node's files, in `results/`:
  - `results.jsonl`, `backend.jsonl`, `chunks.log.txt` (the driver's `chunks.log`), `armcheck-all-80fbb51.json`;
  - `relay.jsonl`, with every `src` replaced by `<host-lan>` or `<docker-bridge>`;
  - `report.json`, the output of `tb_node.py report`, which reads each trial's AOS ledger and kernel events.

The relay gateway address is redacted as well.

Setup:
- Strata `qwen3.8-flash-next-nvfp4-nvfp4` through `node_relay.py`, N = 1, Harbor 0.25.0;
- AOS dist `v0.1.10-344-g4c58b42` (sha256 `ec35150f…959a`) for the whole run;
- schedule sha256 `305e0861…`, seed 20261207.

| arm | setting |
|---|---|
| A | run-wide reasoning budget 2048 (Ch 12's setting) |
| B | every agent's reasoning budget 512 |
| C | every agent's thinking off (`enable_thinking: false`) |

## Per arm

| | A | B | C |
|---|---|---|---|
| counted trials | 40 | 39 (seq 25 interrupted) | 39 (seq 22 interrupted) |
| reward 1.0 | **40** | **39** | **33** |
| total wall | 2.52 h | 2.15 h | 4.19 h |
| mean / median wall | 227.2 / 149.0 s | 198.1 / 105.0 s | 387.2 / 97.9 s |
| max wall | 857.1 s | 751.5 s | 2,719.2 s |
| model calls (armcheck) | 493 | 564 | 1,764 |
| largest answered prompt | 27,536 tokens | 39,381 tokens | 261,423 tokens |
| context-window refusals | 0 | 0 | 1 (seq 46, 262,846 tokens) |
| `memory.compacted` events | 0 | 0 | 0 |

No trial had a Harbor exit other than 0, and none had an exception.

## Per task

Each cell gives passes / counted trials, then the mean wall in seconds, then the largest answered prompt in
thousands of tokens.

| task | A | B | C |
|---|---|---|---|
| break-filter-js-from-html | 5/5, 290 s, 13k | 5/5, 176 s, 18k | 4/5, 373 s, 93k |
| distribution-search | 5/5, 239 s, 17k | 5/5, 340 s, 39k | **2/5, 1,759 s, 261k** |
| fix-git | 5/5, 96 s, 10k | 5/5, 73 s, 9k | 5/5, 53 s, 11k |
| headless-terminal | 5/5, 649 s, 28k | 5/5, 494 s, 28k | 5/5, 225 s, 21k |
| log-summary-date-ranges | 5/5, 85 s, 13k | 5/5, 89 s, 16k | 4/4, 44 s, 10k |
| prove-plus-comm | 5/5, 94 s, 6k | 4/4, 82 s, 7k | 5/5, 65 s, 11k |
| regex-log | 5/5, 292 s, 15k | 5/5, 236 s, 31k | 3/5, 432 s, 99k |
| vulnerable-secret | 5/5, 72 s, 15k | 5/5, 71 s, 14k | 5/5, 78 s, 25k |

## Arm C's six failures

| seq | job | wall | answered calls | largest prompt | how it ended |
|---|---|---|---|---|---|
| 21 | C-r1-regex-log | 906 s | 259 | 98,675 | AOS strict time budget (879 s) |
| 32 | C-r2-regex-log | 234 s | 27 | 35,857 | reward 0 |
| 39 | C-r2-break-filter-js-from-html | 1,168 s | 142 | 93,311 | reward 0 |
| 46 | C-r2-distribution-search | 2,212 s | 176 | 261,423 | refused at 262,846: context window |
| 69 | C-r3-distribution-search | 2,286 s | 141 | 167,761 | reward 0, no call errors |
| 83 | C-r4-distribution-search | 2,719 s | 304 | 247,969 | reward 0, agent exited 1 |

Three of the six are distribution-search. There, arm C's prompts grew toward the window and no compaction
ran. The old trigger counted only the history, at 3 characters per token (629,145 characters), while the
prompt ran at about 2.5 bytes per token. Seqs 46 and 83 passed the 209,715-token mark that the trigger meant to
set. This is the bug fixed in 75edc7d (`docs/design/context-compaction-tokens.md`). The fix is validated
separately, in `../ch15-compaction-validation/`.

## Run integrity

- **armcheck:** ok over repeats 1–5 on 80fbb51.
  - Every ledger call of every counted trial reached the relay with its arm's fields.
  - 0 missing calls, 0 field mismatches, 0 unaccepted non-200 answers.
  - Accepted and listed:
    - one legacy client-gone row (seq 21, cut by AOS's strict budget);
    - one call per interrupted trial, killed with the relay ("interrupted, not relayed");
    - seq 46's context-window refusal.
- **Relay:** 2,856 rows: 2,855 ok, 0 stops, 0 client errors, 1 legacy client-gone row.
- **Chunks:** six chunks, on four driver commits (96e09df, ed66330, 08eaf9f, 80fbb51).
  - The first three ended on stops that led to driver fixes:
    - a relay 502, which was a client going away (ed66330);
    - an interrupted trial's unrelayed last call (08eaf9f);
    - seq 46's refusal (80fbb51).
  - The fourth ended at the 06:00 quiet window, the fifth started nothing before the 08:55 window, and the
    sixth finished the run.
  - The dist never changed.
