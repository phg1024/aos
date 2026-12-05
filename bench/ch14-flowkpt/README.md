# Chapter 14: flow-matching facial landmarks (S1: pinned source and sizing)

The chapter trains the flow-matching landmark model from `phg1024/generative-facial-keypoints` on the node's
2080 Ti, with AOS agents. This directory is step S1: the source pinned, an environment for it, and a sizing
run that tells Book what a round costs. Nothing here has run on the card yet.

## Layout

| Path | What |
| --- | --- |
| `upstream/` | The source at commit `129094483c75361eb0766f61ae56aec818066aea` (2026-10-07), byte for byte. Never edited: a test checks every file against `UPSTREAM.json`. |
| `UPSTREAM.json` | Repository, commit, the tarball's sha256 and each file's sha256. |
| `env/versions.env` | Pins: the overlay's packages and the DINOv2 revision. |
| `env/build_env.sh` | Builds the env (`flowkpt`) and fetches the weights (`dino`), in a CPU Ray job. |
| `sizing/sizing.py` | The measurements, on the source's own code. |
| `sizing/cardrun.py` | Runs sizing under Chapter 13's NVML memory cap and "card busy" check. |
| `node/sync.sh`, `node/submit.sh`, `node/job.sh` | Sync to the node, submit to Ray, the Ray entrypoint. Modelled on Chapter 13's phase0 scripts. |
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

`report.json` has these sections:
- `env`: the card, PyTorch, CUDA, and whether bf16 is supported natively or only emulated.
- `inventory`: what the NAS copy actually holds:
  - 300-W images by folder, missing `.pts` and points per file;
  - every 300-VW video's frames, fps, size and codec;
  - the source's own split sizes.
- `decode`: ms per sample for a 300-W load and crop, a 300-VW random frame (open, seek, read, as the source
  does for every sample) and 300-VW sequential frames.
- `loader`: the source's DataLoader with 8 workers, in samples per second.
- `encoder`: DINOv2 at batch 32 in fp32, fp16 and bf16: ms and peak memory.
- `step`: one training step at batch 32, per precision.
  - **full** is the source's step: DINO, then DiT loss, backward, Adam.
  - **cached** is the DiT alone, on stored features.
  - fp16 uses a GradScaler, which the source lacks; bf16 has none, as in the source.
- `sample`: the 25-step Euler sampler, which is what evaluation costs.
- `cache`: DINO features for 4096 real samples written as fp16. Training then reads them back, cold
  (pages dropped with `posix_fadvise`) and warm.
- `epoch`: the source's own path, the real loader with DINO, for up to 30 minutes. It records steps per
  second and the fraction of the time spent waiting for data.
- `projection`:
  - the full epoch's time;
  - the cache's size and build time;
  - the cached epoch's time, for 300-VW at frame strides 1, 2, 5 and 10.

No loss or error value is recorded, only whether every loss was finite.

## What sizing has to settle for the round design

- **Caching the frozen DINO features** makes a step the DiT alone, but it conflicts with the source as it
  stands. The source draws a new random crop margin (0.1 to 0.3 per side) every time it loads a sample, so
  the encoder's input differs on every epoch.
  - A cache fixes one crop per sample, or a few stored augmentations. That is a change to the training
    recipe, and the agents could make it themselves.
  - The full fp16 cache is 393 KB per sample. 300-VW's frames are most of the data, so the frame stride
    decides whether the cache fits on disk (`projection.strides`).
- **300-VW decode.** The source opens the video and seeks for every sample. If `decode.300vw_random` is
  slow, the loader starves the card (`epoch.data_wait_fraction`). A decoded-frame cache, or sequential
  reads, would be the fix.
- **bf16 on Turing.** `env.bf16_supported_native` and `step.full.bf16` against `step.full.fp16` show what the
  source's bf16 autocast costs on this card.

## Tests

```
cd bench/ch14-flowkpt && python -m unittest discover -s tests
```

The tests need PyTorch, numpy and Pillow. Stand-ins replace cv2, transformers, hydra, omegaconf, loguru,
tqdm and tensorboard where those are missing.
