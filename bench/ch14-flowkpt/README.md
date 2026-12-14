# Chapter 14: flow-matching facial landmarks (S1: pinned source and sizing)

The chapter trains the flow-matching landmark model from `phg1024/generative-facial-keypoints` on the node's
campaign GPU, with AOS agents. This directory holds S1: the source pinned (`upstream/`), the cleaned version the agents start from
(`start/`, S1b), an environment, and a sizing run on `start/` that tells Book what a round costs. Nothing here has run on the card yet.

## Layout

| Path | What |
| --- | --- |
| `upstream/` | The source at commit `129094483c75361eb0766f61ae56aec818066aea` (2026-10-07), byte for byte. Never edited: a test checks every file against `UPSTREAM.json`. |
| `UPSTREAM.json` | Repository, commit, the tarball's sha256 and each file's sha256. |
| `env/versions.env` | Pins: the overlay's packages and the DINOv2 revision. |
| `env/build_env.sh` | Builds the env (`flowkpt`) and fetches the weights (`dino`), in a CPU Ray job. |
| `start/` | The agents' starting point: upstream's models, objectives and hyperparameters, with identity splits, NME, fixed eval crops, precision options, full checkpoints and an exact resume. `start/CHANGES.md` maps each fix to upstream's lines. |
| `sizing/sizing.py` | The measurements, on `start/`'s own code. |
| `sizing/cardrun.py` | Runs sizing under Chapter 13's NVML memory cap and "card busy" check. |
| `node/sync.sh`, `node/submit.sh`, `node/job.sh` | Sync to the node, submit to Ray, the Ray entrypoint. Modelled on Chapter 13's phase0 scripts. |
| `figures/examples.py` | The results-example figure's data: three gated rounds' predictors on held-out items, run as the gate runs them. Harness only; its output (face crops and numbers) never enters this repository. |
| `tests/` | Unit tests on the Mac: CPU only, with stand-ins for the source's imports the Mac env lacks. |

Two Chapter 13 files are used in place, not copied: `bench/tet-campaign/node/windows.py` (the quiet windows)
and `bench/tet-campaign/reference/memcap.py` (NVML). `sync.sh` ships them beside this directory, in the
repository's layout, so the relative imports work on the node too.

## Portable paths

The source already takes its data from `DATA_300W` and `DATA_300VW`, so it is used unchanged:

- `DATA_300W` is any tree of images (`*.png`, `*.jpg`, `*.jpeg`, matched case-sensitively) with a `.pts`
  beside each. An image without one stops training with FileNotFoundError; the inventory counts them.
- `DATA_300VW` holds one directory per video, each with `vid.avi` and `annot/NNNNNN.pts`.
- On the node they default to `<scratch>/data/300W` and `<scratch>/data/300VW`.
- The weights live in the Hugging Face cache `<scratch>/hf`, with `refs/main` set to the pinned revision. So
  the source's `from_pretrained("facebook/dinov2-base")` loads them with `HF_HUB_OFFLINE=1` and never
  fetches anything.
- Hydra writes `runs/` under the working directory. Each job's working directory is its own run directory.

## Environment

The env is a venv with `--system-site-packages` on top of Chapter 13's tet env, which already has
PyTorch 2.7.1+cu128 built for sm_75.

- It adds the source's other packages, pinned: transformers, tokenizers, safetensors, huggingface-hub,
  opencv (the headless build), hydra-core, omegaconf, loguru and tensorboard.
- PyTorch, numpy and Pillow are held at the base's versions, and the build fails if any of them would be
  installed into the overlay.
- The tet env is only read.
- `<scratch>/envs/locks/flowkpt/<time>/` records `pip.lock` (the overlay), `base.lock` and the constraints.
  `build_env.sh flowkpt --from-lock DIR` rebuilds exactly that set, with no resolver.

**Downloads.** `build flowkpt` installs about ten wheels from PyPI, roughly 100 MB with their dependencies.
`build dino` fetches three files of DINOv2-base (about 350 MB), at revision
`f9e44c814b77203eaa57a6bdbbd535f21ede1415`. The user approved the weights on 2026-12-04. The PyPI packages
need their own approval.

## The order on the node (Eval)

All are Ray jobs submitted with `node/submit.sh <name> <mode>`, after `node/sync.sh`. This is Book's order:
1. `unpack`: the archives in `<S>/data/raw`, each checked against `node/raw.sha256` (home lab's shas;
   `AOS_CH14_RAW_SUMS` overrides), into `<S>/data/{private,staging,300VW,300VW-extra}`. Nothing is ever
   overwritten.
2. `prep`: `hidden/prep_300w.py`, run on the tet env's python (`AOS_CH14_BASE_PYTHON`), since the
   flowkpt env doesn't exist yet. It runs the IBUG check and builds `<S>/data/300W-prep`. Book reads its
   report before going on.
3. `build flowkpt`: the PyPI wheels (approved 2026-12-04).
4. `build dino`: the DINOv2 weights.
5. `place`: `hidden/place.py`. It builds the agents' linked data tree and `<S>/hidden` (S2), with
   extra.zip's exclusions.
6. `sizing`: on `start/`.
7. `frames`: the jpg frames, linked into the agents' and the hidden trees, and the gate's inputs cut from them.
8. `preflight SET`: `campaign/preflight.py`, scripted rounds of both arms through the driver on the card,
   with no model key.
9. `campaign NAME ROUNDS`: `campaign/campaign.sh`, one arm's campaign. The budgets are parameters
   (`AOS_CH14_*`). Their defaults are the user's decision of 2026-12-05: one campaign per arm, 10 rounds,
   3600 GPU seconds a round, 36000 for the campaign. The agents get 5400 s a round, with the gate outside it.
   The hidden gate (`campaign/gate.py`) runs after aos in every round, the same way for both arms.
   While aos runs, `campaign/cardwatch.py` samples the card every 5 s from outside every scope. The ledger
   refuses a round that used the card outside trainrun, or that ran past 1.1 × its GPU budget + 60 s
   ("breach: ...").
   A campaign with `NAME/inject.json` (`{"mode": "supp", "min_age_s": A, "max_age_s": B}`) uses
   `campaign/inject.py` in its fault round instead of the campaign's injector: it kills a training trainrun
   that has a checkpoint, either at the campaign's trigger or once the run has run half its own timeout,
   clamped to [A, B]. It is for the supplementary arm-B fault round (Book, after ch14-b2).
   A round whose job was stopped from outside (by hand, or by the disk guard) stays open in the ledger, and the
   driver will not go on past it. With no driver running, the operator closes it with
   `campaign/ledger.py close NAME-DIR --round R --attempt K --as void|refused --reason TEXT`: void runs the round
   again as attempt K+1 and counts toward no stop rule but the campaign's GPU seconds; refused is a failed round.
   The reason is shown in ledger.md as written. The closed round's directory is kept; the next attempt gets a new
   one.

10. `place --final`: `hidden/place_frames.py --final`, a CPU job after `frames`. It cuts Book's final grade,
    every item of `S/hidden/manifests/final.json`, from the same jpg frames and in the same way as the gate's
    inputs, into `S/hidden/final-frames` (about 18 GB). Every gate item's crop and labels must come out
    byte-identical to `gate-frames`', or nothing is kept.
11. `final-grade CAMPAIGN/NN-A:SHA`: `hidden/final_grade.py` on the card. It runs one gated candidate's archive
    over the final cut, as the gate runs it, checks that it reproduces the gate on the gate's items, and writes
    the grade to `S/hidden/final-grade/<name>`. The definition is
    `reports/ch14-window-rerun/FINAL-GRADE.md`.

## Sizing (what Eval runs)

These are Ray jobs, submitted from the Mac. Each one checks the quiet windows; `sizing` also needs the data
on the node.

```
AOS_CH14_HOST=<ssh name> AOS_CH14_SCRATCH=<abs> bench/ch14-flowkpt/node/sync.sh
AOS_CH14_BASE_PYTHON=<tet env>/bin/python bench/ch14-flowkpt/node/submit.sh b1 build flowkpt
bench/ch14-flowkpt/node/submit.sh b1 build dino
AOS_GPU_NAME=<card name, spaces as _> bench/ch14-flowkpt/node/submit.sh s1a sizing
```

Each of these also needs AOS_RAY, AOS_RAY_ADDRESS, AOS_RAY_RESOURCES and AOS_CH14_SCRATCH, as for
Chapter 13.

- **Limits.** Sizing has 5400 s (`AOS_CH14_SIZING_SECONDS`) and a 9000 MiB NVML cap (`AOS_CH14_VRAM_MIB`).
  The allocator is capped to the same, so a section that does not fit fails as "oom" rather than being
  killed.
- **Outputs.** The report is `<scratch>/runs/sizing/<name>/report.json`. `cardrun.json` records the outcome:
  ok, failed, card busy, memcap or timeout.

`report.json` has the sections listed in `sizing/sizing.py`'s docstring.
- `inventory` also builds the identity split (`flowkpt.splits`) into the run directory, so it shows at
  once whether the NAS copy has every 300-W set and all 114 videos.
- `decode` compares decoding a 300-VW frame per sample with pre-extracted png and jpg frames.
- `step`, `encoder` and `sample` time fp32, fp16 and bf16.
- `cache` builds a real `flowkpt.cache` and trains from it, cold and warm.
- `epoch` runs `start/`'s training path for up to 30 minutes.
- `projection` turns those into epoch, cache and frame-storage costs at 300-VW strides 1, 2, 5 and 10.

No loss or error value is recorded, only whether every loss was finite.

## What sizing has to settle

- **The default precision.** `start/` defaults to fp32, provisionally. Compare `step.full` across fp32,
  fp16 and bf16, with `env.bf16_supported_native`.
- **Whether to cache the features** (`data.feature_cache`), and how many training crop variants
  (`data.cache_variants`): `cache` and `projection.strides`.
- **Whether to pre-extract the frames** (`data.frames`), and as png or jpg: `decode` and
  `epoch.data_wait_fraction`.

## The results-example figure (Eval)

`submit.sh <name> examples A B R` runs `figures/examples.py` on the card: A, B and R are `CAMPAIGN/NN-A:SHA`
for arm A's best round, arm B's counted best and arm B's refused round, each with the first 8 or more hex digits of
its checkpoint's sha256. Each round's gate archive (`gate/archive`) is run through `gate.run_predictor`, confined
and capped as the gate runs it, on the gate's inputs and on the 300-W private set cut the gate's way. Six items are
picked by the rule in the script's `SELECTION`. The output, `<scratch>/runs/examples/<name>/` (`items/*.jpg`,
`examples.json`, `SOURCE.json`), goes to the book repository, never to this one.

## Tests

```
cd bench/ch14-flowkpt && python -m unittest discover -s tests
```

The tests need PyTorch, numpy and Pillow. Stand-ins replace cv2, transformers, hydra, omegaconf, loguru,
tqdm and tensorboard where those are missing.
