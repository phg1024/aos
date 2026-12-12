# Chapter 13, Phase 0: the gsplat baseline

Scripts for the plan's Phase 0 (`ch13-tet-campaign-plan.md`, draft 3): the two
envs, the dataset, and gsplat fits of lego, ficus, ship and drums at 400 × 400
on the campaign GPU. The steps that download need the user's approval first: the
dataset, each env, and the LPIPS weights.

## Environment

| Variable | Used by | Meaning |
| --- | --- | --- |
| `AOS_CH13_SCRATCH` | all | absolute scratch directory on the node |
| `AOS_CH13_HOST` | `sync.sh` | the node's ssh name |
| `CONDA` | `submit.sh` build | the absolute path of conda or mamba on the node, for the tet and gsplat builds (it is not on the jobs' PATH) |
| `AOS_DATASTORE` | `submit.sh` data | the absolute DataStore directory on the node |
| `AOS_GPU_NAME` | `job.sh`, `submit.sh` | part of the card's name, spaces as underscores: `Campaign_GPU` |
| `AOS_EXPECT_DRIVER` | `job.sh`, `submit.sh` | the recorded driver version: `595.99.02` |
| `AOS_RAY`, `AOS_RAY_ADDRESS` | `submit.sh` | the ray command and the cluster address |
| `AOS_RAY_RESOURCES` | `submit.sh` | `{"<host resource>":0.001,"vram_mib":8500}`; a build uses the host resource alone |
| `AOS_RAY_MEMORY` | `submit.sh` | host memory each job reserves, default 17179869184 (16 GiB) |
| `AOS_P0_FIT_SECONDS` | `submit.sh`, `job.sh` | the limit for each fit, default 3600 |
| `AOS_BUILD_SECONDS` | `submit.sh`, `build_job.sh` | the limit for a build, default 7200 |

## Order

1. `sync.sh` copies `phase0`, `node`, `reference`, `campaign` and `tests` to
   `<scratch>/code`. The gsplat-env checks run there with
   `../envs/gsplat/bin/python -I -m unittest discover -s tests -p test_phase0.py`
   (CPU only). The other test files need the repository: Go, and
   `workflows/` where the repository keeps it.
2. The envs, each a Ray job with no GPU (4 CPUs, 16 GiB, the host resource):
   `CONDA=<conda on the node> submit.sh e-tet build tet`, then the same with
   `e-gsplat build gsplat`, then `submit.sh e-lpips build lpips-weights`, which
   needs no conda. Never run `build_env.sh` on the
   host by hand: the host is shared with Strata. `build_job.sh` runs it
   under nice and ionice, with 3 compile jobs, in a `systemd-run --user`
   scope of its own (`ch13-build-<env>-<UTC time>`, MemoryMax=14G);
   `<scratch>/phase0/builds/<name>/build.started` says whether the scope
   was used. Conda's package cache is `<scratch>/conda-pkgs`. Locks go to a
   new `<scratch>/envs/locks/<env>/<UTC time>/` each time; a rebuild can
   pass `--from-lock <that dir>`.
3. `AOS_DATASTORE=<DataStore on the node> submit.sh d1 data <Drive file id> [--license-id <id>]`:
   a Ray job with no GPU (2 CPUs, 4 GiB, the host resource) that runs
   `data/data_job.sh` on the node. It fetches the zip once to the DataStore
   with its sha256 record (`fetch_dataset.py`, with the host's python3 alone:
   the node has no curl) and, only with `--license-id`, the folder's
   `license_CC_BY.txt` beside it, then unpacks the four scenes
   to `<scratch>/data` with their tree hashes (`unpack.py`). Logs and the
   manifest go to `<scratch>/phase0/runs/d1/`. Never run these on the Mac or
   by hand on the host.
4. `submit.sh tc1 toolchain`: both envs on the card, written to
   `<scratch>/phase0/runs/tc1/toolchain-{tet,gsplat}.json`. In the gsplat env,
   csrc rasterizes and backpropagates with the trainer's own options
   (`train_blender.raster_options`), and LPIPS-VGG loads from `TORCH_HOME`
   with the network shut. Each report records peak VRAM: PyTorch's peak, and
   NVML's view of the card, its whole used figure beside this process's own.
5. `submit.sh p0 baseline`: lego with seeds 0, 1 and 2, then ficus, ship and
   drums with seed 0, each scored at 7k and 30k steps. Results go to
   `<scratch>/phase0/runs/p0/`; the table is in `summary.md`.
6. `submit.sh v1 visuals`: lego and ficus with seed 0, the baseline's fits
   with `--visuals`. Beside each fit's report, `<scene>-s<seed>-visuals/`
   holds, for 7k and 30k, `step-NNNNN/model.npz` (the Gaussians, re-renderable
   with `gsplat/render_gaussians.py`), one PNG per view for r_0, r_50, r_100
   and r_150 (ground truth | render | error on a fixed 0 to 0.25 scale), and
   `views.json` with each view's PSNR; and `<scene>-s<seed>-contact.png`, the
   four renders at 30k. 146 bytes a Gaussian a step, plus about 1 MB a PNG.

The Ray submission id is `ch13-p0-<mode>-<name>`. A used run name is refused.

**Quiet windows** (06:00–07:00 and 08:55–09:10 Pacific). `submit.sh` refuses
a job whose worst case, started now, would cross one, and says when it could
start: toolchain 1,380 s; baseline (limit + 180 s) per fit, 6.3 h for the
default six; a build its limit + 180 s. Inside a job, a fit that would cross a
window is not started: the job ends with exit 8 and lists the fits left in
`remaining.txt`, to submit again under a new name. The card never idles
waiting.

**Processes.** Each fit and toolchain check runs under `timeout` in a process
group of its own, recorded in `<run>/fit.pgid` while it runs, with
`AOS_CH13_RUN` in its environment. Only that group is killed, and the node
check (`node/health.sh`) finds leftovers by those, never by command line, so
a `tail -f` of a log is safe. A fit writes its report after each evaluation;
a killed fit keeps its 7k numbers and is marked failed.

**After `ray job stop`:** Ray sends SIGKILL a few seconds after SIGTERM, and
the job's trap kills its group within 2 s. Then check:
- for a fit: no `<scratch>/phase0/runs/*/fit.pgid` left, and `nvidia-smi`
  shows nothing of ours on the card;
- for a build: `systemctl --user status <unit>` (the unit is in
  `build.started`) reports it gone. A build's scope leaves Ray's cgroup, so
  Ray's own stop does not reach it; the job's trap stops that unit by name.

## The quality bar (set 2026-11-12)

Phase 0's baseline is debugged until it is right before any freeze or tet
work leans on it.

1. **The published protocol.** The acceptance check runs as the 3DGS paper's
   Blender table does: 800 x 800, a white background, all 200 test views, 30k
   steps, PSNR, SSIM and LPIPS-VGG. Our 400 px numbers are not comparable to
   it. At 800 px the ground truth is the composite on white alone, with no box
   average, rounded to 8 bits.
   `submit.sh a1 baseline --size 800 lego:0 ficus:0 ship:0 drums:0`.
2. **Acceptance.** Each scene's test PSNR at 800 px must come within 0.5 dB of
   the paper: lego 35.78, ficus 34.87, ship 30.80, drums 26.15. Any residual
   over 0.5 dB gets a named cause, with a test, never a shrug.
3. **Then** the 400 px campaign baseline runs again with the final recipe:
   lego with 3 seeds, the others with 1. Done: p1, below.
4. **The recipe's differences from 3DGS** are recipe fields and job options,
   so each can be measured on its own. Since a4 the defaults are 3DGS's
   values; gsplat 1.5.3's example (p0, a1) is one command line away:

   | field (job option) | default (3DGS's, since a4) | gsplat 1.5.3's example | 3DGS (graphdeco-inria/gaussian-splatting, read 2026-11-12) |
   | --- | --- | --- | --- |
   | `opacity_reset` (`--opacity-reset`) | `3dgs` | `none` (never resets, as released) | resets at 3k, 6k, 9k, 12k |
   | `opacities_lr` (`--opacities-lr`) | 0.05 | 0.05 | 0.05 in `arguments/__init__.py` at f11001b (2023-10-23) and in the initial 2023-07 release, which made the paper's numbers; 0.025 on main since the 2024-08/10 releases. **Same as ours.** |
   | `loss_ssim_padding` (`--ssim-padding`) | `same` | `valid` | `same`: `utils/loss_utils.py`, `F.conv2d(..., padding=window_size // 2)`. **Differs.** |
   | `init_colors` (`--init-colors`) | `3dgs` | `uniform` RGB in [0, 1] | `3dgs`: `scene/dataset_readers.py` draws SH DC uniform in [0, 1/255]; `storePly` writes `SH2RGB(shs) * 255` as `u1`, and `fetchPly` reads it back over 255, so every point is 127/255. **Differs.** |
   | `init_quats` (`--init-quats`) | `identity` | `random` | `identity`: `scene/gaussian_model.py` `create_from_pcd`, `rots[:, 0] = 1`. **Differs.** |

   The initial points, scales and opacities match 3DGS (`create_from_pcd`).
   The points are 100,000, uniform in [-1.3, 1.3]^3. The opacities are
   logit(0.1) for both. The scales are both log(sqrt(mean squared distance to
   the 3 nearest neighbours)), with init_scale 1.0. Two small differences, not
   recipe fields:
   - 3DGS clamps the squared distance at 1e-7, where we clamp the distance.
     Neither is ever reached here: the points' typical spacing is about 0.03.
   - 3DGS computes the distances with `distCUDA2` (simple-knn) and we use an
     exact `cKDTree`. Whether simple-knn's search is exact has not been
     checked.

   A run whose fits disagree on the size or on any of these fails
   `summarize.py`. A report from before a field existed reads as what it ran
   with: gsplat's example, without resets.

**How the bar was met (2026-11-12; 800 px, PSNR at 30k against the paper).**

| run | recipe | lego 35.78 | ficus 34.87 | ship 30.80 | drums 26.15 |
| --- | --- | ---: | ---: | ---: | ---: |
| a1 | gsplat's example + 3DGS resets, s0 | 35.43 (−0.35) | 34.35 (−0.52) | 31.11 (+0.31) | 26.00 (−0.15) |
| a1 + a2 | the same, ficus s0, s1, s2 | | 34.11 ± 0.21 (−0.76) | | |
| a3 | ficus s0, all three 3DGS choices | | 34.865 (−0.005) | | |
| a4 | all three 3DGS choices (the defaults now) | 35.764 (−0.016) | 34.851 ± 0.015, 3 seeds (−0.019) | 30.862 (+0.062) | 26.143 (−0.007) |

a4 meets the bar on every scene, well inside 0.5 dB. Ship's worst test views,
92–101, are a camera coverage gap that the paper had too (above).

**Which choice does the work (a5: ficus s0 at 800 px, one change from a1
each).** SSIM "same" alone gave 34.200 (−0.150 against a1's 34.350), identity
rotations alone 34.185 (−0.165), and 3DGS colours alone 34.857 (+0.507).
3DGS colours alone also match a3 and a4 in the 7k score (33.24, against
31.19), the Gaussian count (294k against 224k) and the count above opacity
0.05 (138k against 98k). Only the colours were measured to matter, and only
on ficus, one seed per choice. The other two moved PSNR by less than the old
recipe's seed spread (0.21). All three stay at 3DGS's values anyway, because
a4's acceptance ran with all three and the bar is "match 3DGS".

**Why uniform-random colours cost ficus about 0.5–0.75 dB and 70k Gaussians:
a hypothesis, not tested.** Adam moves every parameter by roughly its learning
rate per step, whatever the gradient's size. Opacity's rate (0.05) is 20 times
the colour's (sh0, 0.0025). So when a Gaussian's colour is wrong, the fastest
fix the loss has is to make it transparent: in 60 steps opacity can fall from
0.1 to below `prune_opa` (0.005), while the colour can move about 0.04 in RGB.
With uniform-random colours, most of the 100,000 initial points are far from
both the white background and the scene's colours, so many vanish in the first
few hundred steps. They are pruned from step 600, before densification has
seeds where they were. 3DGS's grey start (127/255) is equally wrong
everywhere and no Gaussian is an outlier, so more survive to be cloned and
split. A thin, sparse scene like ficus would feel this most, which fits the
larger 7k gap (2 dB) than 30k gap (0.5 dB), and the 70k fewer Gaussians. What
would settle it, on the card for about a minute each at 400 px: ficus s0 for
3,000 steps under both colour starts, with gsplat's DefaultStrategy verbose,
which prints duplicated, split and pruned counts every 100 steps. Add the
survivors at step 600 binned by their initial colour's distance from grey.
The hypothesis predicts far more pruning at steps 600–1,500 under uniform
colours, concentrated on the points far from grey.

**The ±1.5 cube holds.** With a4's recipe the largest extent of the fitted
Gaussians (opacity above 0.05) is ship's: max |coordinate| 1.369 (max |p99.9| 1.363), at 30k. Drums, the one scene past 1.5
under a1's recipe (p99.9 1.715, max |coordinate| 1.862), falls to 1.122. So
the tet mesh's ±1.5 cube contains every scene's content, and the from-npz
check of what lay past 1.5 is no longer needed. What lay past 1.5 under
a1's recipe was presumably floaters, which the better start does not grow;
that was not checked.

**The campaign quality baseline: p1 (2026-11-12).** It is 400 px with the
final recipe (9b93f08's defaults), 30k steps, all 200 test views, and the
default six fits. Every fit is up on p0 (gsplat 1.5.3 as released, gsplat's
example recipe):

| scene | seeds | PSNR | SSIM | LPIPS-VGG | Gaussians | p0 PSNR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| lego | 0, 1, 2 | 35.704 ± 0.034 | 0.9877 ± 0.0001 | 0.0112 ± 0.0001 | 275,792 ± 8,981 | 34.660 ± 0.356 |
| ficus | 0 | 33.226 | 0.9871 | 0.0121 | 211,159 | 27.399 |
| ship | 0 | 31.577 | 0.9172 | 0.0826 | 263,452 | 25.246 |
| drums | 0 | 26.784 | 0.9565 | 0.0366 | 265,318 | 25.664 |

- **Lego's seed spread:** 0.034 dB of PSNR over 3 seeds, against p0's 0.356.
- **Cost:** a fit trains in 367–397 s (412–435 s wall), with NVML peaks of
  1.10–1.17 GB.
- **Extents:** the widest is ship's, max |coordinate| 1.368 (max |p99.9| 1.360),
  inside the ±1.5 cube.
- **Where it lives:** the reports are in `reports/tet-campaign/phase0-p1/`,
  `summary.md` among them.
- **Comparability:** these 400 px numbers are the campaign's reference. They
  are not comparable to the paper's 800 px table; a4 is the check against
  that.

**Camera coverage.** `python3 -I reference/coverage.py <scene dir>` prints,
as JSON, each test view's elevation, azimuth, nearest train camera and the
angle to it, in the order of a fit report's `psnr_per_view`. A residual run of
test views that no train camera comes within 15 degrees of is the dataset's
layout, and the paper had it too: ship 92-101 is one (7 degrees up, nearest
train 16-20 degrees away). lego 2-12 is not.

**800 px estimates**, from p0 at 400 px (about 8 min a fit, peak 1.29 GB) and
not measured:
- **Time:** 15 to 30 min a fit. A fit's limit defaults to 7,200 s at
  `--size 800`, so four fits span 8.2 h of the quiet-window check; they fit
  after 09:10.
- **VRAM:** about 2.5 to 3.5 GB peak, well under the 8,500 MiB reservation. The
  training images on the card grow from 192 MB to 768 MB, the Gaussians grow
  in number, and LPIPS-VGG activations at 800 px add about 1 GB during
  evaluation.
- **CPU:** the evaluation's SSIM and PSNR cost 87 ms a view on the Mac, about
  35 s a fit.
- **Visuals:** about 4 MB a comparison PNG and 146 bytes a Gaussian a step for
  the models. That is over the 90 MB budget at 800 px, so the acceptance runs
  are baselines, without `--visuals`.

## Recipe and scoring (decided 2026-11-11)

- **Recipe:** gsplat 1.5.3's `simple_trainer.py` defaults, with choices
  made for Blender scenes: 100,000 random initial points in [−1.3, 1.3]³ as
  3DGS does (there is no SfM), a white background, and the loss's SSIM as its
  own PyTorch convolution instead of the `fused_ssim` package, checked at
  startup against `quality.ssim` to 1e-9. Since a4 (2026-11-12) it also matches
  3DGS where gsplat's example differs: opacity resets, SSIM "same" padding,
  grey initial colours and identity rotations (the quality bar, above).
- **Opacity resets (added 2026-11-12, after p0):** gsplat 1.5.3 never resets
  opacities. `gsplat/strategy/default.py:195` at the v1.5.3 tag reads
  `if step % self.reset_every == 0 & step > 0:`; `&` binds tighter than the
  comparisons, so it is `step % reset_every == (0 & step) > 0`, never true.
  gsplat #735 (2025-06-24, in 1.5.3) added `& step > 0`; #776 (2025-08-22,
  in no release) made it `and`. The recipe's `opacity_reset` is `"3dgs"` by
  default: after each unchanged `step_post_backward`, the trainer calls
  gsplat's own `reset_opa` with `prune_opa * 2` (0.01) at 3000, 6000, 9000
  and 12000, as 3DGS and #776 do. `"none"` (`--opacity-reset none`) is 1.5.3
  as released, as p0 ran; a report without the field is `"none"`, and
  `summarize.py` fails a run whose fits disagree on it. Refinement's
  `pause_refine_after_reset` was never dead: it follows the step count, not
  the reset, and is 0 by default, so nothing pauses (3DGS does not either).
- **Ground truth:** composited on white at 800 px, box-averaged to 400 px,
  rounded to 8 bits.
- **7k:** a checkpoint of the 30k run, whose learning rate is still
  decaying, as in gsplat's example; not a run that ends at 7k.
- **LPIPS-VGG:** `lpips_vgg`, with inputs mapped to [−1, 1] (the LPIPS
  authors' convention), is primary, here and in the post-hoc grade.
  `lpips_vgg_3dgs`, with inputs passed as [0, 1], is secondary, kept only for
  comparison with published 3DGS tables.
- **The card:** Ray must give it by UUID. If `CUDA_VISIBLE_DEVICES` is an
  index, the node check stops the job and home lab is asked; nothing
  overrides the variable.
- **gsplat comes from PyPI only.** If its sdist lacks the CUDA sources, the
  build stops; fetching it from GitHub is a separate download, not approved.

## Tests

    python3 -m unittest discover -s bench/tet-campaign/tests -p 'test_*.py'
    bash bench/tet-campaign/tests/test_phase0_scripts.sh
