# The tet campaign's driver

The driver side of the Chapter 13 campaign (plan: `ch13-tet-campaign-plan.md`, draft 3).
Everything here is standard-library Python and bash: no PyTorch, no GPU, no model. The
trusted package the rounds measure with (`reference/`: `tetref`, the prepare and render
children, `bench.py`, the gate's checks) is written separately; this side calls it only by the
command lines in the workflow. Since decision 12 (2026-11-14) a round speeds up rendering a fixed
fitted model on four scenes (lego visible, ficus, ship and drums hidden); the gate is archive,
recordcheck, purity, build and renderqual, and the ledger ranks by bench's geometric-mean speedup.

| File | What it does |
| --- | --- |
| `make_workflow.py` | Writes `workflows/tet-round.json`, one round's template, and `workflows/tet-round-research.json`, the same round with web research for the coordinator alone (tet-5); `--limit` prints a round's outer limit |
| `render.py` | Fills the template for one round; refuses unplain or nested paths and a used round |
| `stage.py` | Once per node: splits the unpacked scenes into `visible/` and `hidden/`, read-only, with tree hashes; `--verify` before each round |
| `ledger.py` | The append-only ledger: resume, the stop rules, the best candidate, the agents' `ledger.md` |
| `outcome.py` | One round's outcome from the verdict artifact, the gate's saved reports and the bench record |
| `identity.py` | The model endpoint's identity, before and after each round; the key stays in its file |
| `treehash.py` | A candidate's tree hash after the size cap; `--keep` keeps a read-only copy by its hash |
| `regate.py` | A kept candidate's gate checks again, with no agents: the driver's re-gate of the best, and `--checks archive,purity,build,renderqual,speed` for re-gating past bests post hoc |
| `campaign.sh` | The Ray entrypoint: one gated `aos run` per round |
| `analyze.py` | Measures 4–7 from the ledger and each round's state; 1–3 with the post-hoc grade |

## Layout on the node (`$AOS_CH13_SCRATCH`)

```
code/            phase0, node, reference, campaign, workflows/tet-round*.json (sync.sh)
envs/tet/        the campaign's env; its python3 runs every trusted script
frozen/          written at the freeze: meshes/, freeze.json (reference.fit_lego_seconds, tolerances, thresholds)
data/            the unpacked scenes; ship and drums stay here, never mounted
visible/lego/    lego's train split: every agent with run
hidden/          lego-test, ficus, ficus-test: the verifier and the gate only
staged.json      the staged directories' tree hashes
campaigns/<name>/
  ledger.jsonl   ledger.md   identity.json   candidates/<tree hash>/   jobs/<utc>-<pid>/
  regates/<best round>-after-<round>/  regate.json  build.json  renderqual.json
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
check. `AOS_TET_VARIANT=research` runs `tet-round-research.json` (tet-5, the networked control): the
coordinator alone holds `web_search`, `web_fetch` and `allow_network`, and may leave notes in
`coordinator/research.md`, which the writer reads; no role that runs commands has network. A campaign
keeps the template its first job ran (`<campaign>/template`): a job given another runs nothing (exit 2). A job ends rather than waits: exit 8 before a quiet window, and eval resubmits the same
campaign after it; the ledger resumes it. Exit codes: 0 stopped by its rules or this job's rounds
done; 2 usage; 3 node check failed; 5 setup failed; 6 staged data changed (pause, tell Book);
7 endpoint unreachable or key file unsafe; 8 before a quiet window; 9 model identity changed
(pause, tell Book); 143 stopped.

## What the gate judges, and leftovers

A command an agent starts can outlive its agent (setsid, nohup) and keep the writer's access to
the workspace for the rest of the round. So nothing after the `archive` check reads the
workspace: `archive.py` copies the candidate into `verification/gate/archive/candidate`, which no
agent can write, without following any link, under the size cap (2 MB, 2,000 files), and hashes
the copy; `recordcheck.py` ties the bench record to that hash; purity, build and renderqual
take `--candidate` that copy. The driver keeps the copy as the round's
candidate, and a workspace that differs from it at the end of the round is a pipeline failure.
`bench.py` must do the same: copy, hash the copy, build and time the copy.

Each round's `aos run` runs in a systemd scope of its own, `ch13-round-<campaign>-<round>-<attempt>`,
stopped after the round (a process cannot leave its cgroup), and `health.sh` fails while one is
still active. Live, a round never runs without one: if `systemd-run --user --scope` fails, the
driver starts nothing (exit 5). A driver SIGKILLed by Ray skips its trap and leaves its round's
scope running; the next driver reads the open round from the ledger and stops exactly that unit,
`ch13-round-<campaign>-<n>-<attempt>.scope`, never a pattern or another campaign's, and notes it.
(The `.scope` suffix matters: `systemctl stop NAME` without one means `NAME.service`.) `aos` does
not inherit the driver's lock, so a scope that outlives its driver cannot hold it. The round's process group and the `AOS_CH13_RUN` marker remain as second nets.
Inside a round a cgroup does not help, so `bench.py` and `renderqual.py` check the card with
`memcap.py` before, during and after every timed section: a compute process outside their own
tree makes the section infrastructure ("card busy").

## The gate's settings for every agent, and a defective best

The gate's children run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and
`OMP_NUM_THREADS=8` (`fitrun.child_env`, `childrun.ALLOC_CONF`). The driver reads both from that code
and exports them, and `aos` passes its environment to every run, so a verifier measures what the gate
will (tet-5 round 6's verifier measured peak memory without the allocator setting and failed a
correct candidate).

A verifier can only refuse its own round, even when the defect it found came with the best the round
started from (tet-4: rounds 8 and 9 found round 7's slot drain; round 7, then round 10 built on it,
stayed best). So after a round refused by its verifier (`refused_by` "verdict fail"), the next thing
the driver does, before another round or the stop, is re-gate the best: `regate.py` builds the kept
candidate and runs renderqual on it again, fresh poses and the repeat check. A best that fails is
dethroned in the ledger, and the best falls back to the new best before it, which is re-gated in
turn; one that passes, or meets infrastructure, stands. The verifier's word only calls for the
re-gate; the gate decides it. `ledger.md` shows each re-gate in the best's row.

- A re-gate is a fresh draw, so a correct but borderline best can be dethroned by missing the
  quality bar on new poses, not only by the repeat (tet-4 round 10's gate worst was 39.3 dB; tet-3
  saw 3.8 dB of spread between draws on ship). That is the gate's own rule. `regate.json`'s reason
  names the check and the scene that failed.
- A re-gate that meets infrastructure leaves the best standing and is not retried: the due re-gate is
  spent. A flaky node can therefore let a flagged best stand; `ledger.md` shows it.
- The driver runs a re-gate outside any round's systemd scope. Its children are confined and are
  killed by process group past their bound, and `health.sh` runs before the next round, but a process
  a re-gate leaves behind is not recorded in any round's `leftovers.txt`.

## The gate checks' contract

Every check prints its JSON report on stdout, nothing on stderr (it moves stderr to
`<report>.log`), and writes the same bytes to `--report`, which must not exist yet
(`refcommon.report_to`); under 64 KiB, which is what AOS's run tool keeps. `outcome.py` checks
each saved report against the hash the gate recorded, keeps from `renderqual` each scene's PSNR
and artifact (and its `infrastructure`, which makes a rerun), and needs from `archive`
`{"candidate_sha256": ..., "work": {"sha256": ...}}`. A check's output directory (`--out`,
`--into`) must not exist yet: the verifier can write in the verification directory before the
gate runs, and nothing it left there may be reused. `build.py` keeps every compiler cache under
its `--out` (TORCH_EXTENSIONS_DIR, CUDA_CACHE_PATH, TRITON_CACHE_DIR; nothing under $HOME), so no
build reuses another's objects.

## bench.py's speedups

Per scene, against the reference's freeze-time frame time (`frozen/freeze.json` reference.scenes,
the start package measured as a candidate is), not one timed in the round; the headline is their
geometric mean. The round's own reference run (the start package on lego) is only the drift
check: outside ±10 percent, the record names an infrastructure cause and the round is rerun.

## Tests

`tests/test_campaign.py` (unit), `tests/test_gate_scripts.py` (archive, recordcheck, workhash
against AOS's Go, purity, memcap), `tests/test_landlock.py` (the child confinement; its child
tests need Linux), and `tests/test_campaign_driver.sh`, which runs `campaign.sh` end to end
against a stub `aos` whose gate runs the real `archive.py` and `recordcheck.py`, with stub
`nvidia-smi`, systemd and model endpoint. Run them on the Mac and in a Linux container.
`python3 -I reference/landlock.py` prints what the node's kernel can enforce, for the preflight;
UDP and connect() to pathname Unix sockets are covered at no Landlock ABI.
