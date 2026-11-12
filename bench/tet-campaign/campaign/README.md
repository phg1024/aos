# The tet campaign's driver

The driver side of the Chapter 13 campaign (plan: `ch13-tet-campaign-plan.md`, draft 3).
Everything here is standard-library Python and bash: no PyTorch, no GPU, no model. The
trusted package the rounds measure with (`reference/`: `tetref`, `tetloop.py`, `bench.py`,
the gate's checks) is written separately; this side calls it only by the command lines in
the workflow.

| File | What it does |
| --- | --- |
| `make_workflow.py` | Writes `workflows/tet-round.json`, one round's template; `--limit` prints a round's outer limit |
| `render.py` | Fills the template for one round; refuses unplain or nested paths and a used round |
| `stage.py` | Once per node: splits the unpacked scenes into `visible/` and `hidden/`, read-only, with tree hashes; `--verify` before each round |
| `ledger.py` | The append-only ledger: resume, the stop rules, the best candidate, the agents' `ledger.md` |
| `outcome.py` | One round's outcome from the verdict artifact, the gate's saved reports and the bench record |
| `identity.py` | The model endpoint's identity, before and after each round; the key stays in its file |
| `treehash.py` | A candidate's tree hash (`reference/refcommon.tree_hash`) |
| `campaign.sh` | The Ray entrypoint: one gated `aos run` per round |
| `analyze.py` | Measures 4–7 from the ledger and each round's state; 1–3 with the post-hoc grade |

## Layout on the node (`$AOS_CH13_SCRATCH`)

```
code/            phase0, node, reference, campaign, workflows/tet-round.json (sync.sh)
envs/tet/        the campaign's env; its python3 runs every trusted script
frozen/          written at the freeze: meshes/, freeze.json (reference.fit_lego_seconds, tolerances, thresholds)
data/            the unpacked scenes; ship and drums stay here, never mounted
visible/lego/    lego's train split: every agent with run
hidden/          lego-test, ficus, ficus-test: the verifier and the gate only
staged.json      the staged directories' tree hashes
campaigns/<name>/
  ledger.jsonl   ledger.md   identity.json   candidates/<tree hash>/   jobs/<utc>-<pid>/
  rounds/<NN>-<attempt>/  workspace/candidate  bench  verification/gate  ledger  trusted
                          coordinator  state  workflow.json  run.log  outcome.json
```

## Running it

```
AOS_CH13_SCRATCH=... AOS_BIN=.../aos AOS_GPU_NAME=2080_Ti AOS_EXPECT_DRIVER=595.99.02 \
AOS_LLM_BASE_URL=... AOS_LLM_MODEL=... AOS_LLM_KEY_FILE=... \
  campaign.sh <campaign> [rounds for this job]
```

`AOS_TET_MODE=scripted` runs a scripted model for the preflight, with no key and no identity
check. A job ends rather than waits: exit 8 before a quiet window, and eval resubmits the same
campaign after it; the ledger resumes it. Exit codes: 0 stopped by its rules or this job's rounds
done; 2 usage; 3 node check failed; 5 setup failed; 6 staged data changed (pause, tell Book);
7 endpoint unreachable or key file unsafe; 8 before a quiet window; 9 model identity changed
(pause, tell Book); 143 stopped.

## The gate checks' contract

Every check prints its JSON report on stdout, nothing on stderr (it moves stderr to
`<report>.log`), and writes the same bytes to `--report`, which must not exist yet
(`refcommon.report_to`); under 64 KiB, which is what AOS's run tool keeps. `outcome.py` checks
each saved report against the hash the gate recorded, and needs from `fit-lego` and `fit-ficus`
`{"fit": {"wall_seconds": ...}, "quality": {"pass": ...}}`, and from `archive`
`{"candidate_sha256": ..., "work": {"sha256": ...}}`.

## Tests

`tests/test_campaign.py` (unit), `tests/test_landlock.py` (the child confinement; its child tests
need Linux), and `tests/test_campaign_driver.sh`, which runs `campaign.sh` end to end against a
stub `aos`, `nvidia-smi` and model endpoint. Run them on the Mac and in a Linux container.
