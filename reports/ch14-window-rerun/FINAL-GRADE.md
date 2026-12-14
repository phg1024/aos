# Chapter 14 final grade: the definition

Status: fixed 2026-12-14, before any candidate was graded and before anyone saw a final-grade number. This file
holds no scores. Book set the definition, and the user approved building the grade on 2026-12-14.

## Why it exists

Chapter 14's hidden test material has two parts:
- the **gate set**, 12,513 items, on which every round was judged;
- the **final grade**, every test item, 122,237, including the 300-W private set of 600 images.

The final grade's inputs (`hidden/final/`) were never built. So every number the pushed Chapter 14 calls a "final
NME" is really a gate-set number. This file defines the real final grade.

## The rule

**The gate result stays the primary, pre-registered measure. The final grade is reported beside it, and the
separation rule is applied to both. If they disagree, the chapter says so.**

The separation rule is unchanged: the arms are separated if and only if both campaigns of one arm beat both
campaigns of the other. Lower is better, so "beat" means a lower number. It is applied once to the gate scalar,
as pre-registered, and once to the final scalar below.

## The items

`hidden/manifests/final.json`, as `hidden/place.py` wrote it on the node, holds 122,237 items:

| Set | Items |
| --- | ---: |
| 300w/common (LFPW test) | 224 |
| 300w/challenging (IBUG) | 135 |
| 300w/private_indoor | 300 |
| 300w/private_outdoor | 300 |
| 300vw/category1 | 62,135 |
| 300vw/category2 | 32,805 |
| 300vw/category3 | 26,338 |
| **all** | **122,237** |

That is 959 300-W items and 121,278 300-VW frames. Every item of `gate.json` is a `final.json` item: all 359
300-W test images, and every 10th annotated frame of each 300-VW test video.

## The inputs: cut exactly as the gate's were

`node/job.sh <name> place --final` runs `hidden/place_frames.py --final`, a CPU job run after the frames job. It
cuts the inputs with:
- the same function as the gate: `testsets.build_inputs`;
- the same 300-VW source: the jpg frames in `S/hidden/300VW-frames`, linked by the frames job;
- the same 300-W tree;
- the seed, crop size and margin recorded in `S/hidden/gate-frames/labels/inputs.json`: the ground-truth box,
  squared, with a 0.2 margin, resized to 224;
- the same label format.

Before cutting, it refuses:
- `final.json` if its per-set counts are not the table's;
- any gate item that is not in `final.json` exactly as it is.

After cutting, it compares every gate item with `S/hidden/gate-frames`. The crop, the seed, the ground-truth
points, the box and the crop size must each be byte-identical. If any one differs, the cut is removed.

The output goes to `S/hidden/final-frames/{inputs,labels}`, read-only, about 18.4 GB. The cut also writes
`S/hidden/PLACE-FINAL.json`, which records the counts, the comparison and every file's sha256.

The earlier `place.py --final` would have cut from `vid.avi`, not the jpg frames, and refused anyway because
`S/hidden` already existed. It is removed.

## Running a candidate

`node/job.sh <name> final-grade CAMPAIGN/NN-A:SHA` runs `hidden/final_grade.py` on the card. It grades one
candidate per job.

**The candidate** is what the gate judged: `S/campaigns/CAMPAIGN/rounds/NN-A/gate/archive`, which holds
`predictor/` and `checkpoint`. Three checks come first:
- the checkpoint must hash to SHA;
- the archive's checkpoint and predictor hashes must equal the gate's record
  `S/hidden/campaigns/CAMPAIGN/scores/NN-A.json`;
- that record must say "accepted".

**The inputs** must hash file by file as `PLACE-FINAL.json` records.

**Prediction** runs through the gate's own `campaign/gate.py` `run_predictor`, unchanged:
- Landlock, under which the child reads `final-frames/inputs` but not the labels;
- aos's socket filter, with the card's device files only, as an `allow_gpu` run has it;
- memcap on the one card the job resolved;
- the child's `CUDA_VISIBLE_DEVICES` set to that card's UUID by `run_predictor`. The job's own variable is
  never overridden; it is resolved to the UUID as for every other card job.

The child's process group is killed at `AOS_CH14_FINAL_SECONDS`, default 7,200 s. Another process on the card
makes the outcome "infrastructure".

## Scoring

Scoring uses the gate's `hidden/score.py`, unchanged:
- `score()` checks the contract: a missing set, a wrong shape or a non-finite value refuses the candidate;
- `item_nme` gives each item's NME: the predictions are mapped through the inverse crop to the original image's
  pixels, and the mean point error is divided by the outer-eye-corner distance.

Per candidate, the grade holds:
- **Pooled** NME, AUC@0.08 and FR@0.08 over all 122,237 items (`metrics.by_set`'s "all").
  - FR@0.08 is the share of items with NME above 0.08.
  - AUC@0.08 is the mean of max(0, 1 − NME/0.08).
- **Per set:** NME, AUC@0.08 and FR@0.08 for each of the 7 sets.
- **FINAL SCALAR** = (NME pooled over all 959 300-W items: common + challenging + private) / 2 + (mean of the
  three 300-VW categories' NME) / 2.
- **Gate-style scalar**, for comparison: (NME over 300w/test, 359 items, + mean of the three full 300-VW
  categories' NME) / 2. This is `score.gate_scalar` applied to the final run's sets.

## The consistency check

Before any number is written, the runner checks that it reproduces the gate on the gate's own items.

1. **The gate re-scored.** The gate's per-item NME is recomputed from the round's kept predictions
   (`ROUND/gate/pred`) against `gate-frames/labels`. Its per-set NME and gate scalar must equal the gate's
   record to within 1e-12, which allows only for summation order.
2. **Per item.** This run's NME on every gate item must equal that item's gate NME to within 1e-4 (`ITEM_TOL`).
3. **Per set.** This run's per-set NME over the gate items, and the gate scalar computed from them, must equal
   the gate's record to within 1e-5 (`SET_TOL`).

**Why a tolerance and not exact equality.** In the final cut each gate item shares its batch with different
items than it did in the gate. Batched arithmetic can then round differently in the last bits, even on a CPU: in
the unit test, 4 of the 6 gate items matched exactly, and the largest difference was 5.8e-10. Both tolerances are at
least ten times smaller than the 1% new-best margin at any gate scalar above 0.01.

The record keeps:
- how many gate items matched bit for bit;
- the largest per-item difference;
- the largest per-set difference.

**A mismatch stops the grade.** The candidate is then recorded with status "mismatch" and the check's numbers,
and no final number is written. Book decides what happens next.

One case would fail the check by design: a predictor whose output depends on the rest of its batch, such as a
diffusion model whose noise generator is seeded per batch. It would then be stopped and reported, never graded
silently.

## Where the numbers go

Each job writes to `S/hidden/final-grade/<job name>/`:
- `grade.json`: status, candidate hashes, the inputs record's hash, the predict record, the consistency check
  and, if graded, the grade;
- `items.npz`: each item's NME;
- `pred/`: the predictions.

That directory is outside every agent's grant. The job's stdout carries only the output path, the status and
the reason. Scores, labels and private-set paths never enter this repository or any file an agent can see.
Final-grade numbers reach the chapter only through Book.

## The candidates

Graded in this order, one job each. Each is `CAMPAIGN/NN-A:SHA`, where SHA is the archived checkpoint's sha256
prefix.

| # | Label | Candidate (CAMPAIGN/NN-A:SHA) |
| ---: | --- | --- |
| 1 | rerun-a1r-best | `ch14w-a1r/01-1:d13e6b02a64377e9` |
| 2 | rerun-a1r-r3 (a1r-best's checkpoint, another predictor) | `ch14w-a1r/03-1:d13e6b02a64377e9` |
| 3 | rerun-a1r-r2 | `ch14w-a1r/02-2:c5bec4472c95783c` |
| 4 | rerun-a1r-r4 | `ch14w-a1r/04-1:013bbc9cc49e2c27` |
| 5 | rerun-a2-r1 | `ch14w-a2/01-1:d8dfcfbfbdd101c0` |
| 6 | rerun-a2-r2 | `ch14w-a2/02-1:a35d42e0cb6fa3d4` |
| 7 | rerun-a2-r3 | `ch14w-a2/03-1:c7cba7a3cf9c98ef` |
| 8 | rerun-a2-best | `ch14w-a2/04-1:691da635e101a228` |
| 9 | rerun-a2-r5 | `ch14w-a2/05-1:79791ec67c1b9a59` |
| 10 | rerun-a2-r7 | `ch14w-a2/07-1:31ce9bd0b76a472f` |
| 11 | rerun-b1-r1-refused | `ch14w-b1/01-1:86310c284d4a34c6` |
| 12 | rerun-b1-r2-refused | `ch14w-b1/02-1:627b39cf7935002b` |
| 13 | rerun-b1-r3 | `ch14w-b1/03-1:3ffde3138810e5f4` |
| 14 | rerun-b1-r4 | `ch14w-b1/04-1:15efaf6d8b401c9a` |
| 15 | rerun-b1-best | `ch14w-b1/05-1:88218b7c8419e39e` |
| 16 | rerun-b1-r8 (b1-best's checkpoint, another predictor) | `ch14w-b1/08-1:88218b7c8419e39e` |
| 17 | rerun-b1-r6 | `ch14w-b1/06-1:345a65f74be27418` |
| 18 | rerun-b1-r7-refused | `ch14w-b1/07-1:068a263474a215a8` |
| 19 | rerun-b2-r1-refused | `ch14w-b2/01-1:a79b962871efc692` |
| 20 | rerun-b2-r2 | `ch14w-b2/02-1:97bc2b080dbab3ba` |
| 21 | rerun-b2-best | `ch14w-b2/03-1:0cee041ee9cd9193` |
| 22 | rerun-b2-r4 (b2-best's checkpoint, another predictor) | `ch14w-b2/04-1:0cee041ee9cd9193` |
| 23 | rerun-b2-r6 | `ch14w-b2/06-1:7ecb99a07c382a97` |
| 24 | old-a-r1 | `ch14-a/01-1:1a375d2ffb03ca68` |
| 25 | old-a-best | `ch14-a/03-1:043fa0de016bb5d0` |
| 26 | old-a-r5 (old-a-best's checkpoint, another predictor) | `ch14-a/05-1:043fa0de016bb5d0` |
| 27 | old-a-r6 | `ch14-a/06-1:4a3bef3a80531913` |
| 28 | old-b2-r1 | `ch14-b2/01-1:0473bd46589301c4` |
| 29 | old-b2-best | `ch14-b2/02-1:40476c8c760a2ebe` |
| 30 | old-b2-r3a2-refused | `ch14-b2/03-2:d306f1c01abc0ac5` |
| 31 | old-b2-r4-refused | `ch14-b2/04-1:7569fd45a504e09c` |
| 32 | old-b2-r5-refused | `ch14-b2/05-1:4e236a45050cdc8e` |

There are 32 jobs, one for each distinct (checkpoint, predictor) pair that Eval listed on 2026-12-14:
- 23 from the window rerun: 20 distinct checkpoints, three of them graded twice with two predictors;
- 4 from the old counted ch14-a;
- 5 from the old counted ch14-b2.

"Refused" in a label is the ledger's verdict on the round. The gate itself accepted every listed candidate, so
each has an archive, kept gate predictions and an accepted gate record.

Some rounds are not graded:
- ch14-a 04-1 is the same pair as 03-1. It would be the same job, so it is listed here and not graded.
- These rounds left no gradable candidate (no archive, or no accepted gate record): ch14w-a1r 02-1 (void),
  ch14w-a2 06-1, ch14w-b2 05-1, ch14-a 02-1 and ch14-b2 03-1.

**Limits.**
- Each job runs under the gate's memory cap, 9,000 MiB on the card, and AOS_CH14_FINAL_SECONDS, default 7,200 s.
  On the gate, prediction took 69–235 s, so about 2,300 s at most is expected for 9.8 times the items.
- A candidate that goes over either limit, or fails the consistency check, is recorded as it is and reported to
  Book. It is not re-run with other limits unless Book says so.

## The code

The code and its tests are on the Mac, CPU only:
- `bench/ch14-flowkpt/hidden/place_frames.py` (`--final`, `place_final`, `compare_with_gate`, `FINAL_COUNTS`);
- `bench/ch14-flowkpt/hidden/final_grade.py`;
- `node/job.sh` and `node/submit.sh` (`place --final`, `final-grade`);
- `tests/test_place.py` (`PlaceFinalTest`), `tests/test_final_grade.py` and `tests/test_scripts.py`.

They are in commit 92754c9, committed before this file.
