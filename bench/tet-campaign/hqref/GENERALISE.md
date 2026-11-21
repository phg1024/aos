# The generalisation gap: design note (no code)

Book's ask (2026-11-20), after refine-lego. Refinement on fixed vertices took lego from 27.19 dB (fixed-200k) to
28.44 at 12k iterations. Train PSNR kept climbing (30.5 at 3k, 36.3 at 9k, 39.9 at 20k) while test stayed at 28.4.
The train–test gap is about 11.5 dB, against 3.9 dB for fixed-200k. 5.75M tets x 13 parameters is about 75M
parameters, against 16M observed pixels, and from 9k on the model memorises the train views. The score chases
train error, so stages 5 and 6 added points while test stayed flat.

## Why a fine tet mesh memorises

- **Every tet is free.** Each tet's density and colour are independent. A small tet near the surface is seen by a
  few views at a few pixels each, so it can be painted to fit those pixels exactly, with nothing tying it to its
  neighbours. Gaussians share their colour over a smooth footprint. A Delaunay cell does not.
- **View dependence is per tet.** Degree-1 SH lets each tet change colour with the direction. With few views per
  tet, that is three more free numbers per channel to paint with.
- **Geometry can only be bought with tets.** On fixed vertices an edge in the image needs many small tets around
  it, which multiplies the free parameters exactly where the views are fewest.

## Levers, ranked by expected gain per day of work

| # | lever | work | expected | evidence |
|---|---|---|---|---|
| 1 | Moving vertices (stage 2) | 2 to 3 days left, with the node checks | largest | Both published methods near 3DGS move vertices. Faces aligned with edges need far fewer tets for the same detail, so fewer free parameters. |
| 2 | A smoothness penalty across shared faces | half a day, plus one lego arm | moderate (0.5 to 1.5 dB guessed) | Ties each tet to its neighbours, the missing coupling above. Uniform at first, with two values of its weight, then edge-aware. |
| 3 | Shared colour ("vertex" layout) | half a day for the trainer, plus one arm | uncertain | About 6.5 tets per vertex, so the colour parameters drop about 6x and colour is continuous across faces. Phase 1 dropped it as underfitting at 50k points, a different regime. |
| 4 | Less view dependence (SH1 at a lower rate or penalised) | hours, one arm | small to moderate | CPU ball: the gap fell from 1.86 to 1.05 dB with SH1 frozen, but test fell 0.4 dB. The ball's truth is view-independent and coarser, so this is weak evidence. |
| 5 | Held-out train views for refinement control and early stop | half a day | no PSNR by itself | Stops growth that only memorises (stages 5 and 6), and gives the freeze a model-selection measure that uses no test photo. Needed either way. |
| 6 | A training-time field, baked to per-tet values | 2 to 4 days, pure PyTorch (no download, so no tiny-cuda-nn) | possibly large | Radiance Meshes' route: a multi-resolution grid queried at the centroids, baked at the end. Decision 14 constrains the artifact (a tet mesh with per-tet values), which this keeps; whether the reference may train this way is Book's and the user's call. Slow (millions of queries a step) and risky, so last for now; first if 1 to 3 plateau. |

### 1. Moving vertices

In progress (MOVING.md). Steps 1 and 2 are on main (f3b4033); step 3 (budgets, guard, async rebuild, transfer)
is written in the worktree. Its tests and calib-2 come first.

### 2. Smoothness across faces

- **Penalty.** lambda times the mean, over interior faces, of (s_i - s_j)^2 on the raw densities and of
  |SH_i - SH_j|^2 on the colours, where i and j are the two tets sharing the face (from the mesh's neighbours).
  It is computed on the card in one gather per step, and costs about nothing next to the render. Its gradient
  also enters the density demand refinement accumulates; at lego's sizes it is orders of magnitude below the data
  term per tet, so it is left in (Book, 2026-11-20).
- **Edge-aware, if uniform blurs edges.** Weight each face by exp(-|c_i - c_j| / kappa), with c the tets' current
  DC colour, detached. Faces across an image edge then pay little.
- **Arm.** refine + TV on lego, two values of lambda (1e-3 and 1e-2 of the loss scale), on tetref. No CUDA is
  needed. About 2.5 h each.

### 3. Shared colour

- **Rendering.** tetref renders "vertex" already. In the trainer it is a gather: the corner colours [T, 4, 3]
  come from vertex_sh[tets], and the CUDA corner path does the rest, with PyTorch carrying the gradient back
  through the gather. geomref takes it the same way.
- **Cost.** It changes the Part 2 model format, like C. So it goes forward only if it wins about 1 dB.
- **Arm.** refine-vertex on lego.

### 4. Less view dependence

lr_sh1 at a tenth, or an L2 penalty on the SH1 terms. lego is mostly diffuse, but ship's water is not, so this
is per scene and weak. One cheap arm at most.

### 5. Held-out views

- Fix 10 of the 100 train views as held out from fitting. Scoring and refinement read the held-out PSNR.
- A stage that does not raise it by at least 0.05 dB stops growth, and the fit keeps the best held-out snapshot.
- The final fit could then refit on all 100 views at the chosen recipe.

## The queue

- refine-corner was the wrong next arm: it adds parameters to a model that already memorises. It has run
  (27.38 on a fixed 1.22M-tet mesh, because its budget stopped all growth: see below). C waits.
- Proposed next lego arms, all on tetref, so they need neither calib-2 nor stage 2:
  1. refine + TV at two weights;
  2. refine + held-out stop (with 5);
  3. refine-vertex once the trainer takes "vertex" (half a day).
- Then the first stage-2 arm, refine + vertices, after calib-2 passes, against refine at the same iterations.
- Ship's arms (running now) give the second scene's gap.
