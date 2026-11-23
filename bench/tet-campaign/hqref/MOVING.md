# Moving vertices: design note (no code yet)

Book asked for this beside the study (2026-11-19). It covers what moving vertices would take; Book decides on
building it once lego's B/C numbers are in. It is the lever both published methods that reach near-3DGS
quality share (Radiant Foam: sites moved by gradient; Radiance Meshes: vertices moved, Delaunay rebuilt every
10 steps). It needs a training renderer of its own, and that renderer is also the lever on iterations: every
arm of the study is bound by `tetref`'s 0.4 to 0.6 s an iteration.

## 1. A training renderer with vertex gradients

What the gradient is. In a tet, a ray's segment is [t_in, t_out]. t_in is the largest (b_f - n_f . o) / (n_f . d)
over the faces with n_f . d < 0, and t_out is the smallest over n_f . d > 0, where n_f, b_f are face f's
outward plane. Within one topology, the selected faces are fixed, so t_in and t_out are smooth in the plane,
and the plane is smooth in its three vertices. The segment's length l = t_out - t_in enters through
x = sigma l, and the colour enters through the barycentric coordinates at the two ends (corner colour). So
dL/dv = sum over segments of dL/dt_in dt_in/dv + dL/dt_out dt_out/dv, plus the colour terms. That is exact
within a topology. Like Radiant Foam's and Radiance Meshes', it has no term for a ray that changes tets as a
vertex moves (visibility). The losses those papers train show this suffices.

Two ways to build it:
- **Fused PyTorch.** Extend `tetref.vectorized`. Compute the face planes from the vertices under autograd every
  step, keep each surviving segment's entry and exit face indices (the argmax and argmin `segments()` already
  finds), and recompute t_in and t_out from the gathered planes with gradient. This is about 150 lines on top
  of a copy of `tetref`, and it is the reference for checking the CUDA path. It is no faster than `tetref`,
  and costs about 20% more memory a segment.
- **CUDA, forward and backward** (the one to use for training). The forward is a band walk with per-pixel
  compositing, the structure the Part 1 and Part 2 candidates converged on. It is written fresh as trusted
  code: start2's kernels are a reviewed agent's work, a reference for ideas, not code to adopt. The backward
  re-walks each pixel's sorted segments back to front, keeping the colour composited behind (as 3DGS's
  backward does). It accumulates dL/dsigma and dL/dSH per tet and dL/dt_in and dL/dt_out per segment
  (atomics), then a per-tet kernel turns those into dL/dplane and a per-vertex scatter into dL/dvertex.
  - Target: **under 0.1 s an iteration** at about 2M tets and 400 px, against `tetref`'s 0.45. p2-tet-1's
    best forward was 11.8x `tetref`'s render, and a backward is typically 2 to 3x a forward, so 4 to 6x
    `tetref`'s step looks reachable. That is 100k iterations in 3 h, or a larger mesh in the same time.

## 2. Delaunay rebuild cadence and inversion

- **Steps.** Vertices take Adam steps with their own rate, small and decaying (Radiant Foam: 2e-4 to 2e-6
  of a unit scene, cosine). Between rebuilds the topology is fixed. A moved mesh stops being Delaunay first,
  which is harmless: it stays a valid conforming mesh. A tet inverts only later, and that is not harmless.
- **No inversion, by construction.** At each rebuild, each vertex gets a step budget: a fraction (0.3) of
  its smallest height over the faces opposite it in its star. Each Adam step is clipped to what is left of
  that budget. A vertex can then never cross an opposite face, so no tet inverts between rebuilds. Every
  step also checks the smallest signed volume on the card (one reduction). If it is ever not positive,
  the step is undone and a rebuild runs at once (and is counted).
- **Cadence.** Every 1 step after a densification, growing to every 100, as Radiant Foam does. Plus a rebuild
  whenever more than 10% of the vertices have used their budget.
- **Rebuild cost.** It is hidden by running it asynchronously. scipy's Qhull takes about 10 s at 300k points and about 60 s at 1.5M on the node's CPU.
  A CPU thread triangulates a copy of the positions while training goes on with the old topology. The swap
  happens at the next step: positions that moved meanwhile are kept (still inside their budgets), and the
  new mesh's orientation is checked.
- **Parameter transfer.** Parameters live on tets. Most tets survive a rebuild with the same four vertices
  and are matched exactly, by the sorted vertex quadruple, keeping their parameters and Adam moments. Only
  the tets the flips made new take the old tet under their centroid (the study's walk), with zeroed moments
  (refine.py's finding).
- **The end.** The last 2k iterations freeze the vertices (Radiant Foam's practice) after one final rebuild,
  so the model is a Delaunay, conforming mesh on fixed vertices. That is what Part 2's prepare,
  `artifact.py`'s checks and `tetref` take.

## 3. How tetref still scores it, and how the two are checked

- Every number reported for a model is `tetref`'s, through score.py, as in the study. The training renderer
  never scores.
- **Forward.** The CUDA forward against `tetref` on the same mesh and parameters, renderdiff's way. Unit
  tests use small meshes against `spec.oracle_render`. A node check covers each study scene's mesh at random
  poses, max abs difference at most 1e-4 (float32 order), the bar renderdiff set for candidates.
- **Backward.** Against the fused-PyTorch path's autograd in float64 on small meshes, for density, SH and
  vertices. Against central finite differences for vertices, away from topology changes (gradcheck's
  method, with the tolerance gradcheck's calibration set).
- **During a fit.** Every 1000 iterations one train view is rendered by both and the PSNR between them
  is recorded. A drop below 60 dB stops the fit as a renderer defect.

## 4. Trusted code and tests

| part | estimate |
| --- | --- |
| CUDA forward (walk, sort, composite) and backward (re-walk, plane and vertex gradients) | 1,500 to 2,000 lines |
| Python: autograd Function, build (torch cpp_extension, sm_75, the tet env's toolchain), vertex optimizer with step budgets, async rebuild and exact-match transfer | about 600 lines |
| Fused-PyTorch reference with vertex gradients | about 150 lines |
| Tests: oracle forward, float64 autograd and finite-difference backward, inversion guard, rebuild transfer (identity on unchanged tets), the async swap | about 700 lines |

- **Build.** The trusted parent compiles it once per sync with fixed flags, in the tet env, as `build.py`
  compiles candidates (no download: the toolchain is the env's). It lives in hqref/, never in reference/, so no
  campaign agent sees it.
- **Time.** About 3 to 4 days of Coder work, plus one node calibration job for the forward and backward
  checks, before any study arm uses it.
- **Risks.**
  - Edge-grazing rays give noisy vertex gradients.
  - A rebuild changes topology in a jump, so there may be a loss spike after each.
  - The step budget may make vertices too slow where they need to travel far. Densification puts points
    near where they belong, so travel should be short.
- **Fallback.** If moving vertices does not pay, the CUDA forward and backward alone still give B and C
  4 to 6x more iterations or tets in the same time.

## Stage 1 as built (2026-11-19)

Book's go (2026-11-19): the CUDA forward and backward on a fixed mesh, for densities and the tet and corner colour
layouts, now; stage 2 (vertex gradients, rebuilds) after lego's B/C numbers and stage 1's speed.
- trainer.py, cuda/tettrain.{cpp,cu}: find_hits (the candidate pairs of a band of 100 rows, tetref's plane test,
  count then write), tetref's "key" sort, one thread a pixel for the forward and for the backward. The backward
  walks front to back with S_k = C_p - (contributions up to k), so it never divides by a transmittance. About 500
  lines in all, far under the estimate above: stage 1 has no geometry gradient and no rebuild.
- Its "torch" twin, the same arithmetic in PyTorch, matches tetref's image and tetref's float64 autograd to 1e-11 in
  both layouts on the CPU tests, transparent to opaque, across band boundaries: the backward's formulas are right.
  Whether the CUDA kernels compute them is the node's calibration (calibrate.py) and CudaTrainerTest's to say.
- One change to the checks above: max_abs 1e-4 is not a usable bar. renderdiff measured tetref's own float32
  face-plane ties at 0.0100 on single pixels (cal-f1), and a different summation order moves which tet a tie
  falls to. calibrate.py judges the forward as renderdiff does, by PSNR (at least 60 dB, the in-fit floor) and
  the share of channels off by more than 2/255 (at most 1e-4), and reports max_abs; the gradients by relative L2
  (at most 1e-3) and gradcheck's bad_fraction (RTOL 1e-3, ATOL 1e-4 rms; at most 1e-3) against float64 tetref.

## Stage 2, steps 1 and 2 as built (2026-11-20)

Book's go (2026-11-20), and review of these changes to the design above:
1. The CUDA backward returns gradients to the planes alone (normals [T, 4, 3], offsets [T, 4], heights [T, 4]);
   the planes from the vertices (geomref.planes) and the colours' view directions stay under PyTorch's autograd,
   which carries them to the vertices. There is no per-vertex scatter in CUDA. Per segment, with x = o + t d:
   dt/db = 1 / (n . d), dt/dn = -x / (n . d), dL/dlength = dL/dtau sigma; corner barycentrics add
   dlam/dt = -(n . d) / h, dlam/db = 1 / h, dlam/dn = -x / h, dlam/dh = -lam / h.
2. The backward chooses each hit's entry and exit faces again as find_hits did, so a hit stays 12 bytes.
3. Composite takes the planes as inputs and computes their gradients only when one needs a gradient, so a fixed
   mesh keeps stage 1's path.
4. calibrate.py checks the vertex gradients (trainer.render_geom in float32 against geomref in float64), and
   reports them again on the pixels whose ray grazes an edge (a hit under 1% of its tet's smallest height).
geomref.py is the reference: tetref's image, its hits and faces chosen without gradient, each hit's entry and exit
recomputed from its two planes with gradient. On the CPU in float64 its image is tetref's to 0.0, and its vertex
gradients match central finite differences (36 coordinates a layout, seeds 2 to 4: none off by 1e-4, median
1.5e-7 to 2.3e-7); trainer's hand-written plane backward matches geomref's autograd to about 1e-12.

## After calib-1 (2026-11-20)

calib-1 (64ecd04): the forward matched tetref at about 117 dB, and a step ran 4.07 times tetref's (0.097 s at 200k
points). On the fitted smoke mesh the gradients missed gradcheck's bad_fraction, 3.2e-3 against 1e-3, while their
relative L2 passed. Book's guess: tets behind opaque surfaces, where behind = C - prefix cancels in float32 and the
true gradient is near ATOL. calib-2 measures it three ways (calibrate.py):
- the control, tetref's own float32 autograd against float64, the arms' training renderer today;
- where the bad elements sit (log10 |g64| and the tet's largest entry transmittance, bad against all);
- the backward's prefix in three modes (trainer.PREFIX, tettrain.cu's prefix_mode): float (stage 1), a Kahan
  compensated prefix, and double (C recomputed in double in a first pass over the pixel, the prefix in double),
  each with its seconds a step.
Book's rule, applied by prefix_decision(): a mode trains arms if its rel L2 is at most 1e-3 and its bad_fraction at
most tetref32's on every case; one that passes 1e-3 for under 10% more time a step is kept regardless.

## Step 3 as built (2026-11-20)

moving.py's Motion, in fit.py under recipe "vertices" (renderer cuda, or torch for tests), as planned above with
Book's three additions:
- the rate is lr x EDGE (Radiant Foam's 2e-4 is for a unit scene; the cube's edge is 3.0), logged as lr_scaled;
- a swap whose new tets are not all positive at the current positions puts the vertices back where the rebuild
  triangulated them; swap_reverts counts those apart from guard_undos, and revert_share is their share of rebuilds;
- a rebuild with no motion reproduces the mesh, the image, every parameter and every Adam moment bit for bit
  (test_hqref's MovingTest).
Everything else as planned: corners fixed, vertices kept inside the cube, budgets 0.3 of the smallest height around
each vertex, the signed-volume guard after every step, rebuilds asked every 1 to 100 iterations (doubling) or when
10% of budgets are used, Qhull in a thread, tets with the same four vertices keeping their parameters and moments,
the others taking the old tet under their centroid with zeroed moments, the freeze 2000 iterations before the end.
Refinement and motion together: a re-mesh syncs the mesh to the current positions first, maps the vertices'
moments to the kept vertices (the added ones at zero), drops any rebuild in flight and starts the cadence again.
The density demand refinement accumulates is carried through every rebuild with the tets (Fit.per_tet).
On the CPU ball (40 px, refine, 480 iterations, freeze_last 60): test 28.94 dB fixed, 29.59 moving (sync rebuilds),
29.42 (async; **invalid**, see "After refine-move": on the CPU the request's positions were the live vertices, so
Qhull's thread read them as they moved and a revert reverted nothing; the sync figure, asked and swapped in one step,
is unaffected); the train-test gap 1.86 then about 2.5 dB, to watch; 31 to 34 rebuilds, no guard undo, no revert;
the in-fit cross-check against tetref 132 to 158 dB. study.py's refine-move is refine-cuda (refine-holdout on the CUDA trainer,
max_tets 6M, near refine-lego's 5.75M) with moving vertices, so the pair differs only in the motion; refine-cuda
against refine-holdout shows the renderer and its growth. Both wait for Book's review of calib-2 and the holdout
baseline. Each rebuild logs its lag (iterations between asking and applying: Qhull's pace).

## After calib-2 (2026-11-20)

Book's review of calib-2 (d4cefb0):
- **PREFIX stays "float".** Kahan and double agree with it to three figures on every case, so the backward's
  C - prefix is not where the gradients lose. The cancellation guess after calib-1 was wrong.
- **The CUDA trainer is approved for fixed-vertex training** (densities and colours): every case passes Book's rule,
  rel L2 at most 1e-3 and bad_fraction no worse than tetref32's. refine-cuda and refine-cuda-jitter may run.
- **The vertex gradients did not pass** (rel L2 3.0e-3 on hull-200k, 2.5e-2 on hull-300k, 6.3e-3 fitted;
  bad_fraction 3.3e-3 to 7.5e-3), and calib-2 had no float32 control for them. refine-move stays held.

**The CPU repro** (scratch, before any card time). Uniform cube meshes of 2k, 8k and 30k points (13k to 200k tets),
120 px, densities N(0, 1.5), w random, against geomref in float64:

| points | geomref32 rel L2 / bad | torch twin, float32 | float32 choice, float64 arithmetic | local coordinates, float32 |
|---|---|---|---|---|
| 2000 | 1.84e-2 / 9.0e-3 | 1.84e-2 / 9.0e-3 | 1.9e-3 / 5.6e-3 | 1.84e-2 / 8.8e-3 |
| 8000 | 9.1e-4 / 5.5e-3 | 9.1e-4 / 5.6e-3 | 9.2e-5 / 1.6e-3 | 7.9e-4 / 4.5e-3 |
| 30000 | 9.4e-4 / 4.0e-3 | not run | 3.4e-4 / 1.4e-3 | 7.7e-4 / 3.4e-3 |

- **Plain float32 autograd has the same error.** geomref32, PyTorch's own autograd of the formulas, misses by as much
  as the trainer's hand-written backward (its torch twin, the CUDA kernels' arithmetic), to three figures. So the
  kernel is at float32's precision; calib-3 measures that on the card with geomref32 as the control.
- **rel L2 is one vertex.** At 2k points the ten worst vertices hold 99.98% of the squared error, and the worst one's
  error is its whole gradient (10.85 of 10.88). That is why rel L2 jumps between views and meshes (2.5e-2 on one
  hull-300k view, 9e-3 on the other) without scaling with tet size: the 8x is an outlier, not a trend. Their stars
  are mostly ordinary tets (star quality mostly 0.02 to 0.2, against a median tet of 0.44), not slivers.
- **About half the bad fraction is the hit choice.** Choosing the hits and the entry and exit faces in float32 and
  computing everything else in float64 already gives 1.4e-3 to 5.6e-3 bad: a ray near an edge takes the other
  face, a one-sided derivative from the other side. The rest is float32 arithmetic in the entry, exit and composite;
  the planes in float32 alone cost less.
- **Local coordinates do not fix it** (Book's hypothesis). Entry and exit measured from a point on the ray beside
  the tet, each plane through a vertex of its face (n . (a - o_local)), in float32: bad_fraction falls by 2% to 19%,
  rel L2 unchanged at 2k. Translating the whole scene by 25 units does make it worse (bad 0.9% to 5.7%), so absolute
  coordinates matter at that scale, but at ours (|x| up to about 4) they are not the cause.
- **Why it is probably harmless to training.** The errors are float32 rounding on a gradient Adam rescales per
  coordinate, taken from one view a step: the step-to-step change in the gradient is of order 100%, against
  errors over the ATOL of 1e-4 rms on under 1% of vertices. The guard and the budgets bound any one step. That is
  an argument, not a measurement: refine-move against refine-cuda measures it.

calib-3 (calibrate.py, format calibrate-3): the vertex cases alone (--grad-only --prefix-modes float) at hull-200k,
hull-300k and fitted, with geomref32 as the vertices' control. The vertices pass at rel L2 and bad_fraction each
at most VERTEX_MARGIN (1.5, Book's to set) times geomref32's, since the CUDA and PyTorch sums run in different
orders and rel L2 is outlier-dominated. Per vertex, where_bad by visibility and by star edge length, and the ten
worst vertices' share of the squared error.

## After refine-move (2026-11-21)

refine-move-lego (5f68038) tested 28.97 against refine-cuda's 27.91 on 4.72M tets, but its log shows the motion
throttled (Book's review):
- 223 rebuilds, 191 reverted. The 32 that were not: one at 188, 30 in a row from 3002 to 4444 and the freeze, and every
  one of the 3002 to 4444 run has budget_used_max 0 (no vertex had moved). Every swap after real motion reverted.
- The guard was all-or-nothing: one inverted tet undid every vertex's step. The 3002 to 4444 stretch (re-mesh 2 to 3,
  about 1450 steps) is most of the 2165 undos.
- budget_forced on 11,574 of about 18,000 moving steps, so a request went out right after each swap, and a revert
  returned every vertex to the request's positions: about one step of each 54-iteration lag survived.

**A CPU bug found on the way.** Motion.positions() returned .cpu().numpy(), which on the CPU shares the live tensor's
memory: a request's positions followed the vertices, Qhull's thread read them while they moved, and a revert reverted
nothing. On the card .cpu() copies, so the lego runs are unaffected; the async ball number above is invalid. Now a
copy, tested.

**The knobs** (VERTICES, as built by default): guard and revert "local" (only the vertices of the inverted tets go back,
to the step's start or to the request's positions, up to LOCAL_ROUNDS rounds before the whole undo or revert);
pending_budget (while a rebuild is in flight, a ball about the request's positions inside the anchor's); lag_min (the
ball's stand-in for lego's Qhull lag). The log adds per rebuild the inverted count, whether it was local, the vertices
sent back, the motion made while Qhull ran and the part lost, and the slivers (tets under SLIVER of the median volume);
the at-budget share every SAMPLE_EVERY steps; the slivers after each re-mesh.

**The CPU ball** (jitter, refine 150 points to 16k tets, 1440 iterations, lag_min 50, 2 seeds; test, held-out):

| arm | train | held-out | test | revert_share | motion lost |
|---|---|---|---|---|---|
| jit, no motion | 33.44 | 27.98 | 31.04 | | |
| as built | 33.76 | 28.25 | 31.36 | 0.41 | 51% |
| local revert | 33.81 | 28.22 | 31.35 | 0 | 0.3% |
| local revert and guard | 33.63 | 28.01 | 31.05 | 0 | 0.4% |
| pending budget 0.5 | 33.84 | 28.44 | 31.44 | 0.19 | 30% |
| budget 0.5 | 33.60 | 28.28 | 31.33 | 0.31 | 46% |
| local revert and guard, budget 0.5 | 34.36 | 28.65 | 31.69 | 0 | 0.5% |

Run to run the ball moves about 0.3 dB (the two "local" arms behave identically there, the guard never firing, and
differ by that much: the async timing). The ball has no slivers and no guard undos without the 0.5 budget, so it does
not show lego's failure; the last arm led in three paired runs (test +0.50, +0.16, +0.31). Book picked it:
refine-jit-move2 is refine-jit-move with revert and guard "local" and budget 0.5, and lego decides. A sliver-aware
budget waits for lego's sliver counts.

**refine-jit-move2-lego (a33f559) crashed at 8543.** The mechanism worked (186 swaps, all local, none reverted; 3.8%
of the motion lost; no guard undo), but the local guard fired on every step (about 620 vertices sent back a step)
and the at-budget share held near 0.68. The fit died in tetref.screen_boxes' depth test ("a mesh vertex is not in
front of the camera"). That cannot be a position: every vertex is clamped inside the cube (corners at 2.6 from the
centre, lego's cameras at about 4), and a NaN fails `cam_z > 1e-6`. The likely path: an infinite vertex gradient
(1/(n . d) on a grazing face, or a face normal's 1/|cross| on a near-degenerate face, which the local guard lets
form), Adam's step NaN from it, and the guard passing it, since `volume <= 0` is false for NaN. The last positions
were not saved, so this is unconfirmed; the counters below confirm or refute it on the rerun. Now: a vertex whose
gradient is not finite takes none that step (nonfinite_grads counts them); a step that leaves any vertex non-finite
is undone whole and those vertices' moments zeroed (nonfinite_steps); the guard treats a non-finite volume as
inverted.

**refine-jit-move2-r2-lego (42e5393) died at 4220 on a NaN loss**, nonfinite_grads and nonfinite_steps both 0: the
vertices stayed finite, so the NaN came downstream of them (Book's hypothesis: a tet the local guard keeps positive
but near-degenerate, whose float32 planes, heights or n . d then go 0/0 in the render). Two changes, both after Book's
review:
- fit.py stops at the first non-finite loss or param gradient, before Adam spreads it, and dumps the state
  (OUT/nonfinite.npz: positions, tets, params, grads, the view, its jitter and background; nonfinite.json: which
  tensors are non-finite, the planes recomputed in float32 and float64, the mesh's smallest volumes and heights).
  nonfinite_repro.py traces a dump on the CPU. A rerun of refine-jit-move2 on this commit gives the dump.
- moving.py "degenerate" (off by default): a tet that becomes degenerate (volume under SLIVER of the anchor's median,
  or smallest height under HEIGHT_FLOOR of its median) counts as inverted in the step guard and the swap check; one
  already degenerate where the step or the triangulation started does not. refine-jit-move3 is move2 with it. On the
  CPU ball (move2 settings, 2 seeds): test 31.84 against 31.57, held-out 28.68 against 28.31, no non-finite value in
  either; the guard sent back 446 vertex-steps against 28.
The ball never produced a NaN, so it shows the guard is harmless and maybe helpful, not that it is the fix: the dump
decides that.

**The NaN's mechanism (move2-r3, 831ab0b's dump at 550).** One density gradient and 9 vertex gradients were non-finite;
everything forward, the planes included, was finite. The culprit tet's height was 2.6e-10 (median 9.5e-3), its volume
7.76e-14. geomref.planes (and tetref.prepare) orient each face normal by the sign of the opposite vertex's offset; at
coordinates of about 0.5, float32 cannot resolve that sign under a height of about 1e-8 (a hand-made tet: no flip at
1e-7, two of four normals flipped at 1e-8 and at 2.6e-10). A flipped face can leave a ray no exit face, t_out = inf
and an infinite segment: the forward stays finite (alpha 1, nothing behind), and the backward's d_tau x length is
0 x inf. The tet's volume is under tetmesh.triangulate's flat threshold (1e-12 of the largest), so Qhull did not leave
it: the motion flattened it, which move3's degenerate guard refuses. Belt and braces: fit.py's "nonfinite": "mask"
zeroes non-finite gradient rows before Adam, counts them, dumps the first occurrence and stops only after MASK_STOP
(50) masked steps in a row; refine-jit-move4 is move3 with it. nonfinite_repro.py now reports each culprit's flipped
float32 faces, whether Qhull could have left it, and, with a dump's anchor, its shape at the last swap.
The root fix, later and only if flat tets keep appearing in move3's or move4's logs: orient each face in the trainer's
render_geom from the tet's stored positive orientation (a fixed sign per face index), not by the float32 sign test.
tetref, which scores, keeps the sign test, so a flat tet left in a snapshot could score differently from how it
trained.

**refine-jit-move3-lego stopped at 23346 with move2-r3's signature** (best lego before it: 30.33 test at 20k). The
guard's leak: degenerate_rule "prev" exempts a tet degenerate where the step starts, and the floors are recomputed
from the medians at every swap, so a tet that once fell under a floor (a Qhull sliver, born exempt at its swap, or a
tet the moved floors left under) stays exempt and is free to be squeezed further, step after step; per-swap slivers
grew 1, 3, 17, 28 by quarter. degenerate_rule "anchor" exempts only what the last swap left degenerate, computed
once there, and adds H_HARD (1e-6, a hundred times float32's orientation limit): no tet may be moved under it, and
one already under it may not go lower. The root fix is in too: render_geom's orient "index" takes each face's
orientation from the tet's stored positive orientation (trainer.oriented_planes, identical to geomref.planes for any
tet float32 resolves). refine-jit-move5 is move4 with both. nonfinite_repro.py --mesh counts what tetref, which keeps
the sign test, would orient wrongly in a saved snapshot.
Speed: move3 ran 0.50 to 0.97 s a step (move2 0.32 to 0.53, refine-cuda-jitter 0.09 to 0.18), so the degenerate
checks cost about as much as the rest of the motion: shapes() over every tet in float64 (Turing runs float64 at a
32nd of float32) on every local round. fit.py now times render, backward, Adam and the vertex step on every
PROFILE_EVERY-th step (synchronized), per stage, and moving.py the guard, the swaps, the requests and the waits.
Memory: at 4.2M tets move3 allocated about 1 GB more than refine-cuda-jitter at that size (5340 against about 4400
MiB), mostly the float64 temporaries of the full-mesh checks and the planes' autograd; shapes() now runs in chunks of
SHAPE_CHUNK tets.
