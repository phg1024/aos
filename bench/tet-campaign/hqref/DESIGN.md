# A high-quality tet reference for Part 2: design note

Decision 19 (user, 2026-11-19): Part 2's campaigns run on a reference model worth rendering. This note
proposes candidate recipes and the sizing study that chooses between them. Book reviews it before any
four-scene fit.

**The bar (decision 20, user, 2026-11-20).** Each scene's test PSNR within 1 dB of gsplat's p1 row at 400 px:
lego >= 34.70, ficus >= 32.23, ship >= 30.58, drums >= 25.78. Train photos only: no distillation from gsplat
renders and no initialisation from its Gaussians. It replaces the earlier aim of about 2 dB. BAR.md says what
else the 1 dB bar would take.

## Where the current reference loses

The Part 1 reference (`reference/freeze-size.json`): hull shell 0.9, 200k points (1.34M tets), one density and
one degree-1 SH colour per tet, 2500 iterations at constant learning rates, 0.40 s an iteration with `tetref`.
It is about 7.4 dB below gsplat on lego. It has four limits, roughly in order of cost:

1. **Under-trained.** 2500 iterations is 25 passes over the 100 train views, with no learning-rate decay.
   The Phase 1 curves were still rising when they stopped (decision 9).
2. **Tets fixed where the hull put them.** Points are drawn once from a 128^3 visual hull. The grid's voxel
   is 0.023 units, about 3 px at 400 px. Nothing moves or refines them toward where the image error is, so
   a thin rod or an edge inside one tet is one constant density and colour: the blur on the sheets.
3. **Constant colour per tet.** A step of colour across every face. Corner colour (`spec.py` "corner")
   won +0.75 dB at equal iterations (c1).
4. **Degree-1 SH only.** Weak view dependence, which matters most on ship's water.

## What the published Delaunay/tet radiance fields do

- **Radiant Foam** (Govindarajan et al., ICCV 2025, arXiv:2502.01157) is a Voronoi diagram whose dual is a
  Delaunay mesh. Each cell has a constant density and degree-3 SH. The sites move by gradient, with the
  Delaunay rebuilt as they move. It densifies where the loss gradient times the cell radius is high,
  sampling multinomially, growing linearly to half the run. It prunes empty cells whose neighbours are
  empty. It trains for 20k iterations with cosine-decayed rates: density 0.1 to 0.01, SH 5e-3 to 5e-4. Its
  higher SH orders warm up over the first 25%. On Mip-NeRF 360 it is within 0.2 dB PSNR of 3DGS.
- **Radiance Meshes** (Mai et al., CVPR 2026, arXiv:2512.04076) are a Delaunay tet mesh with a constant
  density and a linear colour per tet. Vertices move, with the Delaunay rebuilt every 10 iterations. It
  densifies every 500 iterations by per-tet SSIM and variance error scores. A new vertex goes where the two
  worst rays meet, or at random in the tet. Per-tet values come from an Instant-NGP field queried at the
  centroids during training. It reaches 4 to 9M tets, trains 2.5 to 4.5 GPU-hours on a high-end GPU, and is within
  0.3 to 0.5 dB of 3DGS on Mip-NeRF 360.
- **Tetra-NeRF** (Kulhanek and Sattler, ICCV 2023, arXiv:2304.09987) interpolates vertex features
  barycentrically and decodes them with an MLP. It averages 32.5 dB on Blender. The MLP is ruled out for us
  by decision 14, but it supports interpolated colour.

All three reach near-3DGS quality with **millions of cells, refinement driven by image error, and (two of
them) moving vertices**. They do it with CUDA renderers on a high-end GPU in hours. We have `tetref` (PyTorch,
0.4 to 0.6 s an iteration) on a campaign GPU in at most 3 h, under 8000 MiB. A 3-hour fit therefore gets about 18
to 25k iterations.

## Candidate recipes

All keep the model a conforming Delaunay tet mesh that `tetref` renders exactly. They use train views only,
at 400 x 400 on white. The loss stays 0.8 L1 + 0.2 (1 - SSIM).

- **A. Longer, with decay (fixed mesh).** The hull mesh at 200k or 400k points, 16 to 20k iterations, with
  each rate decayed exponentially to 0.1x by the end. This is the cheapest change, and it tells how much of
  the gap is just training.
- **B. Error-driven refinement (fixed vertices, growing mesh).** Start from the 200k hull mesh. Every
  `refine_every` iterations until `refine_until`, it scores, adds, prunes and re-meshes:
  - *Score.* Each tet gets its visibility-weighted image error over all train views. One extra
    forward/backward per view renders a probe colour (SH DC zero, so every tet is grey 0.5 and nothing
    clamps). The loss is the per-pixel L1 error (detached) times the probe image. Its gradient on the
    probe DC is C0 times the sum over pixels of error times the tet's compositing weight. That sum is
    non-negative, so pixels that disagree do not cancel, unlike the training gradient. Per tet it is the
    error mass the tet carries. Radiance Meshes' error score and Radiant Foam's gradient-times-radius are
    the same idea.
  - *Add.* k tets are sampled in proportion to the score (Gumbel top-k, without replacement), and one new
    point goes at a random interior point of each (Dirichlet(2,2,2,2) barycentrics).
  - *Prune.* A vertex is removed when every tet around it is nearly transparent: opacity
    1 - exp(-sigma h) < 1/255, with h the edge of the regular tet of the same volume. Removing a vertex
    from a Delaunay mesh re-meshes only its star, and the star was empty, so the image does not change.
    Cube corners are never removed.
  - *Re-mesh and transfer.* `tetmesh.triangulate` on the new point set. Each new tet takes the density and
    SH of the old tet that contains its centroid, found by a vectorized walk over the old mesh's neighbours
    from the nearest old centroid. Adam's moments move with them. Unchanged tets map to themselves. Each
    re-mesh records the PSNR of a fixed train view rendered before and after it, as a check that the
    transfer kept the image.
  - *Size.* Each stage multiplies the point count by at most `growth` (1.4), and by less when the last
    stage's peak reserved memory was near the budget: points x min(growth, budget / peak). It stops at
    `max_tets`.

  After `refine_until` the mesh is fixed and the rates decay to the end.
- **C. B, then corner colour.** At `refine_until` each tet's SH is copied to its four corners
  (`spec.py` "corner": each corner's SH at the direction to its vertex, interpolated barycentrically), and
  the fit continues. This is Radiance Meshes' linear colour, which `tetref` already renders.
- **Left out of the study, with reasons:**
  - Moving vertices: the biggest lever the papers use. `tetref` has no gradient on vertices, and the mesh
    would need a Delaunay rebuild every few steps before any tet inverts. That needs its own differentiable
    geometry pass (a training-only renderer; `tetref` would still score the result). That is a large
    piece of trusted code. I propose it only if B and C leave the gap well above 2 dB.
  - SH degree above 1: `tetref`, `spec.py`, the artifact format and start2 all assume degree 1. If ship's
    residual is view-dependent after B or C, it is the next arm.

## What changes for Part 2, by recipe

- **A and B** keep Part 2's interface exactly: per-tet density and degree-1 SH, the same artifact format,
  and start2 runs unchanged. They change the mesh's size: the size cap, `tetref`'s frame time (the speed
  denominator), and renderqual's and bench's time. The study reports each.
- **C changes the model format** to [T, 4, 4, 3] corner SH. That brings in:
  - a new `prepare` input and artifact check (`artifact.py`);
  - a size cap at 228 bytes a tet instead of 84;
  - a start2 that renders corner colour (its kernels are tet-layout only, so it would be ported, and
    re-checked against `tetref`);
  - and possibly the README's rule on what prepare may return.

  Recommended only if the study shows C is worth about 1 dB or more over B at equal time.

## The sizing study

lego and ship, one fit a job, each under about 3 h of fit plus scoring. Each job checks the quiet windows
before it starts (`node/windows.py`). Each fit keeps snapshots at several iterations, scored after the fit.
A snapshot inside a decaying run is not a shorter run's result, and the report marks it so.

| arm | mesh | iterations | expected s/it | fit |
|---|---|---|---|---|
| `fixed-200k` | hull 200k, fixed | 20000 | 0.40 | about 2.2 h |
| `fixed-400k` | hull 400k, fixed | 16000 | 0.49 | about 2.2 h |
| `refine` | 200k, refined every 1500 to 9000 | 20000 | 0.4 to 0.6 | about 2.5 to 3 h |
| `refine-corner` | as refine, corner colour from 9000 | 16000 | 0.5 to 0.7 | about 2.5 to 3 h |

Before them, a `smoke` job (lego, 600 iterations, re-mesh at 200 and 400) checks the memory accounting and
the transfer.

Per arm and snapshot:
- test PSNR / SSIM (`quality.py`, as tetloop scores) and LPIPS-VGG (gsplat's baseline's computation, both
  conventions), against gsplat's p1 30k row;
- train PSNR on 25 views;
- fit wall time, NVML peak (memcap) and PyTorch peaks;
- tets and vertices;
- `tetref` ms/frame over 24 test poses at 400 px under no_grad, with its peak memory;
- before/after PSNR of each re-mesh;
- a comparison figure (test r_0, and a ship view below the hull).

renderqual's and bench's times are estimated from `tetref`'s frame time against the Part 2 gate's measured
times. They are measured with the real tools for the proposed recipe only, before the freeze.

## Expectation, stated before the data

A and B together should recover a good part of the gap. My guess for lego is 29 to 31 dB. The bar, within
1 dB of gsplat (34.70 on lego, decision 20; this said 2 dB before), probably needs moving vertices or C, and
may not fit 3 h on the campaign GPU with `tetref`.
The study's curves (snapshot PSNR against time) show where each arm flattens.

## Where the code lives

`bench/tet-campaign/hqref/` is not in freezepkg's CODE_DIRS and is never mounted into a round. Its results
go to `reports/tet-campaign/hqref/`. Nothing in `reference/` changes for the study. The proposed recipe's
fitter moves into the reference only at the Part 2 freeze, without test-photo numbers in its comments.

## After Book's review (2026-11-19)

- A, B and C approved. C (corner colour, a new model format) is taken only if it beats B by about 1 dB at
  equal time; C's frame time is reported beside its PSNR.
- The 3 h cap is lifted. If an arm's lego curve is still rising at its last snapshot, one longer lego fit of
  that arm runs, up to about 10 h, between the quiet windows (study.py's `--iterations`, `--snapshots` and
  `--fit-seconds`).
- Order: smoke on lego and ship, then lego's four arms, then an interim report, then ship's arms.
- The smoke shows where re-meshing adds points on ship: each re-mesh's points drawn over test r_0, red where the
  tet was transparent (structure the hull missed), blue elsewhere (study.py's added-<stage>.png).
- Moving vertices get a design note of their own now (no code).

## Found while building: Adam's moments of a split tet

On the CPU ball (test_hqref: 40 px, 24 views, 150 points refined to about 6k tets, 480 iterations), refining with
each new tet copying its parent's Adam moments ended 1.5 dB *below* a fixed 600-point mesh on test, and below
it on train too: not overfitting. A split tet's gradients come from fewer pixels than its parent's, but it
inherits the parent's second moment, so its steps stay small for about 1 / (1 - beta2) = 1000 iterations.
growth = 1 (re-mesh, nothing added) reproduced the fixed mesh to the bit, so the transfer itself is exact.
Zeroing the moments of every tet whose size changed (3DGS's practice for new Gaussians) ended 1.2 dB *above* the
fixed mesh; scaling them by the size ratio (first moment by its square, second by its fourth power) tied it.
REFINE's "moments" is "zero"; the other two remain for the record.

## After the smoke (7904caf, 2026-11-19)

Lego's first re-mesh put 25.5% of its 80k points in transparent tets scattered through empty space, and ship's
did the same in the margin. The density part of the score was |dL/d density|; over a white background a
transparent grey tet's gradient asks for *less* density, which it already nearly has, so empty space scored.
The score now accumulates only the demand for more density, max(0, -dL/d density) each iteration
(REFINE "grad_sign": "more"; "abs" stays for the record). fit.json counts the added points outside the visual
hull (where no structure can be), and the added-point figures are drawn over r_0, r_50 and r_100, so ship's
rigging is seen against the sky. On the CPU ball the first re-mesh's points outside the hull went from 26 of 90
to 7 of 90.
