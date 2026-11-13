# Chapter 13, Phase 0: the gsplat baseline

Scripts for the plan's Phase 0 (`ch13-tet-campaign-plan.md`, draft 3): the two
envs, the dataset, and gsplat fits of lego, ficus, ship and drums at 400 × 400
on the 2080 Ti. The steps that download need the user's approval first: the
dataset, each env, and the LPIPS weights.

## Environment

| Variable | Used by | Meaning |
| --- | --- | --- |
| `AOS_CH13_SCRATCH` | all | absolute scratch directory on the node |
| `AOS_CH13_HOST` | `sync.sh` | the node's ssh name |
| `CONDA` | `submit.sh` build | the absolute path of conda or mamba on the node, for the tet and gsplat builds (it is not on the jobs' PATH) |
| `AOS_DATASTORE` | `submit.sh` data | the absolute DataStore directory on the node |
| `AOS_GPU_NAME` | `job.sh`, `submit.sh` | part of the card's name, spaces as underscores: `RTX_2080_Ti` |
| `AOS_EXPECT_DRIVER` | `job.sh`, `submit.sh` | the recorded driver version: `595.99.02` |
| `AOS_RAY`, `AOS_RAY_ADDRESS` | `submit.sh` | the ray command and the cluster address |
| `AOS_RAY_RESOURCES` | `submit.sh` | `{"<host resource>":0.001,"vram_mib":8500}`; a build uses the host resource alone |
| `AOS_RAY_MEMORY` | `submit.sh` | host memory each job reserves, default 17179869184 (16 GiB) |
| `AOS_P0_FIT_SECONDS` | `submit.sh`, `job.sh` | the limit for each fit, default 3600 |
| `AOS_BUILD_SECONDS` | `submit.sh`, `build_job.sh` | the limit for a build, default 7200 |

## Order

1. `sync.sh` copies `phase0`, `node` and `reference` to `<scratch>/code`.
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

## Recipe and scoring (decided 2026-11-11)

- **Recipe:** gsplat 1.5.3's `simple_trainer.py` defaults, with three
  choices made for Blender scenes: 100,000 random initial points in
  [−1.3, 1.3]³ as 3DGS does (there is no SfM), a white background, and the
  loss's SSIM as its own PyTorch convolution (valid padding) instead of the
  `fused_ssim` package, checked at startup against `quality.ssim` to 1e-9.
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
