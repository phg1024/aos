# hqref: sizing a high-quality tet reference for Part 2

Study code for decision 19 (DESIGN.md has the recipes and the plan). Not part of any freeze: hqref/ is outside
freezepkg's CODE_DIRS and is never mounted into a round. Its numbers include test-photo scores, so its output
stays in node scratch and reports/tet-campaign/hqref/, never in reference/.

| file | what |
| --- | --- |
| `refine.py` | numpy/scipy: score-proportional selection, points inside tets, star-only pruning, the neighbour walk, re-mesh and transfer index |
| `fit.py` | one fit: tetloop's loss and views, LR decay, re-meshes with Adam moments carried (zeroed for split tets), the corner switch, snapshots |
| `score.py` | one snapshot with tetref: test and train PSNR/SSIM, renders for LPIPS, frame time and peaks, figures |
| `lpips_score.py` | LPIPS-VGG of the renders in the gsplat env, both of the baseline's conventions |
| `study.py` | one arm on one scene: window check, fit, scores, LPIPS, added-point figures, `study.json` |
| `MOVING.md` | the design note for a CUDA trainer and moving vertices (stage 1 approved; stage 2 after Book's go) |
| `trainer.py`, `cuda/` | stage 1: the training renderer on a fixed mesh, CUDA forward and backward to densities and colours (tet and corner layouts), and its plain-PyTorch twin for the CPU tests |
| `GENERALISE.md` | the design note on the train-test gap after refine-lego, its levers ranked |
| `geomref.py` | stage 2's reference: tetref's image with gradients to the vertices, plain PyTorch, any dtype |
| `moving.py` | stage 2 step 3: the vertices move by gradient between Delaunay rebuilds (budgets, guard, async rebuilds, exact-match transfer, freeze) |
| `BAR.md` | the design note on what decision 20's 1 dB bar would take, levers ranked by gain per card-hour |
| `errsplit.py` | numpy/Pillow: where a fit's test error is (outside the mask, at edges, flat inside), from score.py's renders |
| `calib_vcolour.py` | the card check of per-vertex colour over the vertex field (decision 23): render_vertex with vertex_sh against vdensity and float64 autograd, the constant-colour check, s/it and memory against vden, each under every `--colour-terms` (exact, const, mid; default exact,const) |
| `gsplat_renders.py` | gsplat env, render only: a train_blender.py `--visuals` model's renders of score.py's test, fitted-train and held-out views, in score.py's split-renders layout, for errsplit (gsplat's error by class beside ours) |
| `shscale.py` | a fitted model with its SH linear terms scaled (`--scale 0` is degree 0), everything else kept, for score.py and errsplit (does view-dependent colour memorise?) |
| `bake.py` | numpy/torch, CPU: a per-vertex density model baked to per-tet density (volume mean of exp(l), exact; or sigma at the centroid), tetloop's format |
| `camgap.py` | numpy: where the test and held-out cameras sit against the fitted ones, and whether a snapshot-to-snapshot per-view PSNR change follows that |
| `insidegap.py` | numpy: per camera-gap third, a set's pooled inside and edges PSNR from errsplit.json rows, against a reference set (does a truncated SH win on far views?) |
| `booktiles.py`, `booktiles.sh` | Book's tiles of Part 2 on the HQ reference (photo, reference, candidates, own-prepare bakes, diffs, gsplat): the pilot sheet.py's render path, one PNG per column, index.json for Book only |
| `calibrate.py` | stage 1's node check: the CUDA image against tetref's, its gradients against tetref's float64 autograd, a training step's time against tetref's |

## Running it on the node (eval)

One card, nothing else on it, by hand as guardcal is. With `S=<scratch>`, after `sync.sh`:

```
cd $S/code && TORCH_HOME=$S/torch-home $S/envs/tet/bin/python -I hqref/study.py --arm smoke \
  --scene-dir $S/data/nerf_synthetic/lego --out $S/hqref/smoke-lego --gsplat-python $S/envs/gsplat/bin/python
```

Arms: `smoke` (600 iterations, about 15 min with scoring), `fixed-200k`, `fixed-400k`, `refine`,
`refine-corner` (about 2.5 to 4 h of fit each, plus about 10 min of scoring). The generalisation arms
(GENERALISE.md), each refine's recipe with train views r_5, r_15, ..., r_95 held out of training and scored apart
(train / held-out / test PSNR): `refine-holdout` (their baseline), `refine-tv-hi` and `refine-tv-lo` (a smoothness
penalty across faces at 1e-2 and 2.5e-3), `refine-sh1lo` (SH1 at a tenth of its rate), `refine-vertex` (one colour
per mesh vertex, shared by its tets). `refine-cuda` is refine-holdout on the CUDA trainer (max_tets 6M) and `refine-move` is
refine-cuda with moving vertices (MOVING.md); both only after Book has reviewed calib-2. `refine-cuda-jitter` is
refine-cuda with sub-pixel ray jitter (BAR.md lever 1), one field changed; lever 2 (a random background) has no arm
after its ball check. `refine-cuda-tv-lo`, `refine-cuda-tv-hi`, `refine-cuda-sh1lo` and `refine-cuda-vertex` are the
generalisation arms on the CUDA trainer (refine-cuda plus each one field), which replace the tetref ones in the
queue (Book, after calib-2). After refine-cuda-jitter-lego, jitter is in the base recipe: `refine-jit-tv-lo`,
`refine-jit-tv-hi`, `refine-jit-sh1lo`, `refine-jit-vertex` and `refine-jit-move` are `refine-jit` (refine-cuda-jitter
at 40k, snapshots at 10k, 20k and 30k: the standard length from here) plus each one field, and the refine-cuda-* arms
are unscheduled. `refine-jit-move2` is refine-jit-move with the motion unthrottled (local revert and guard, budget
0.5; MOVING.md "After refine-move"). `refine-jit-ship-b7200` is refine-jit with the refine budget at 7200 MiB
(ship only, by convention: its cap). fit.json's stages log the trainer's hits a render (mean, max, the max's MiB).
After refine-jit-sh1lo-lego, SH1 at a tenth is in the base too: `refine-js` (refine-jit-sh1lo's
recipe), `refine-js-sh1x` (SH1 at 1.5e-4), `refine-js-vertex` (replaces refine-jit-vertex) and `refine-js-move2`
(after refine-jit-move2's rerun completes). `refine-jit-move3` is move2 with degenerate tets counted as inverted.
For ficus, `refine-js-margin` (the margin seeded like the inside, placement.py) and `refine-js-fill` (uniform in
the region). A fit that meets a non-finite loss or gradient stops with its state in OUT/nonfinite.npz and
nonfinite.json; `nonfinite_repro.py --dump OUT/nonfinite.npz [--render]` traces it on the CPU, and `vcol_nonfinite.py --dump OUT/nonfinite.npz [--device cuda --build-dir DIR]` a per-vertex-colour fit's non-finite pixels to their hits through the trainer's own render, on the CPU or the card (plain against guarded colour weights). `ficus_checks.py
reproject` and `ficus_checks.py opacity` are the CPU checks behind the ficus arms (outputs under reports/).
`refine-jit-move4` is move3 with non-finite gradient rows masked (fit.py "nonfinite": "mask"). `refine-js-logd`
and `refine-js-tau` train the density as log sigma and as optical thickness (fit.py "density_param").
A longer run of refine-cuda-jitter:
`--arm refine-cuda-jitter --iterations 40000 --snapshots 10000,20000,30000 --fit-seconds 12000` (the rate decays
over the 40k, so its 20k snapshot is not refine-cuda-jitter's 20k end; the re-meshes stay at 1500 to 9000). The order Book set: smoke on
lego and ship, then lego's four arms, an interim report, then ship's. A longer run of an arm:
`--iterations 60000 --snapshots 10000,20000,30000,40000,50000 --fit-seconds 36000` (it must fit between the
quiet windows: from 09:10 to 06:00).

Where a fit's test error is (CPU only, any python with numpy and Pillow, under a minute a renders file):

```
cd $S/code && $S/envs/tet/bin/python -I hqref/errsplit.py --scene-dir $S/data/nerf_synthetic/lego \
  --renders $S/hqref/refine-lego/renders/test-012000.npz --renders $S/hqref/refine-lego/renders/test-020000.npz \
  --out $S/hqref/refine-lego/errsplit --figure-views r_0,r_50,r_150
```

Stage 1's calibration (one job, before any arm trains with `--renderer cuda`; it builds the module first):

```
cd $S/code && $S/envs/tet/bin/python -I hqref/calibrate.py \
  --scene-dir $S/data/nerf_synthetic/lego --out $S/hqref/calib-1/calibrate.json --build-dir $S/hqref/calib-1/build \
  --fitted $S/hqref/smoke-lego/fit/<mesh-....npz>:$S/hqref/smoke-lego/fit/model-000600.npz
```

calib-3, the vertex gradients alone against geomref32 (their float32 control), after calib-2:

```
cd $S/code && $S/envs/tet/bin/python -I hqref/calibrate.py --grad-only --prefix-modes float \
  --scene-dir $S/data/nerf_synthetic/lego --out $S/hqref/calib-3/calibrate.json --build-dir $S/hqref/calib-3/build \
  --fitted $S/hqref/smoke2-lego/fit/<mesh-....npz>:$S/hqref/smoke2-lego/fit/model-000600.npz
```

The CUDA module is built in a child with reference/build.py's environment for a candidate: the env's own nvcc
first on PATH (anything else is refused: never /usr/local/cuda), CUDA_HOME the env, TORCH_CUDA_ARCH_LIST 7.5,
MAX_JOBS 3, and HOME, TMPDIR and every cache under the build directory (calibrate.py's --build-dir; a study's
OUT/build). The environment, nvcc's version and the sources' sha256 go in build.json, and in calibrate.json's and
fit.json's "build". No wrapper is needed. A fit trained with the CUDA renderer is not bit-reproducible run to run:
its backward adds with atomics, in an order that varies. Every score is tetref's, so the measurement is not.

study.py refuses to start (exit 3) when its planned span would cross a quiet window, and prints when it could
start. It kills the fit past its limit plus 20 min, a snapshot's scoring past a limit from measured times
(score_limit: its renders, tets and colour layout), and any child over 8000 MiB of card memory (NVML). A snapshot whose scoring failed keeps its
mesh and model: the same command with `--rescore` and the same `--out` scores what has no score, without
fitting again.
Everything is written under `--out`; `study.json` after each step.
