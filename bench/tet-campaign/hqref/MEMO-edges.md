# What can move lego's edges by more than 1 dB: memo (no code)

Book's ask (2026-11-24), desk work, no card arm until Book has read it. The question: at about 6M tets, with fixed
vertices, what can move lego's edge-class PSNR by more than 1 dB?

## Where we are

- **The numbers.**
  - logd + error placement at 40k scores test 31.70 against the bar's 34.70.
  - The edges class (errsplit: within 2 px of a photo gradient of at least 0.1, or of the mask's border) is 21.6%
    of the pixels and 88.7% of the squared error, at 24.68 dB.
  - In lego the edges are most of the object's detail: stud rims, gaps between bricks, the tracks. They are not
    only the silhouette (the r_0 figure in reports/.../refine-js-logd-lego/errsplit/).
- **Edge gain and overall test gain.** At an 88.7% error share, the edge gain carries over to the overall test
  PSNR like this:

| edge gain (dB) | 0.5 | 1 | 2 | 3 | 3.6 |
|---|---|---|---|---|---|
| test gain (dB) | 0.44 | 0.88 | 1.72 | 2.54 | 3.0 |

  So the bar needs about +3.6 dB on the edges. A lever worth an arm should promise more than +1.
- **What is ruled out at 6M, fixed vertices.**
  - Tet count: t75, +25% tets, gave −0.02 test and +0.10 train.
  - Point placement inside tets: place-sum gave +0.06, and the edges did not gain more than the whole image.
  - Sampling: aliasing.py, 4×4 supersampled renders, gave +0.49 on edges, but scoring stays at pixel centres.
  - Vertex motion (move5): −1.3 at 10k, 3–6× slower, shelved.
  - Colour degree (SH2/3): no evidence the edges are view-dependent.
- **What that pattern says.**
  - The ruled-out levers all add or move tets of constant value, and none moved test while train kept rising.
  - Train is not the limit: refine-cuda-lego (no jitter, softplus, 6M) reached train 40.6. Its test was 27.9.
  - Every gain since then has come from regularising: jitter, a lower SH1 rate, log density.
  - So the edges are mostly a generalisation problem: each tet is free, an edge needs many small tets, and each
    small tet is seen by few views at few pixels (GENERALISE.md).
  - The levers that can still move edges by more than 1 dB change what one tet can represent at a boundary, or
    tie neighbouring tets together. They don't change how many tets there are or where.

## First, two free checks (scoring only, card minutes, no arm)

Both run on logd-place-sum's 40k model, which is now the base. Neither uses test photos to drive anything.

1. **errsplit on the train and held-out views.**
   - errsplit reads the test split only, and score.py keeps test renders only.
   - Code: a `--split` option on both, about an hour with tests.
   - If train edges are within about 2 dB of train's own inside class while held-out edges sit near test's 24.7,
     the edges are generalisation. Coupling levers lead (1 and 2 below).
   - If train edges are also near 25 dB, the edges are representation, and lever 1's sub-tet boundaries lead.
2. **Is train's flattening at 36.3 an optimisation limit?** (Book's question.)
   - aliasing.py on train views (the same `--split`) scores the train renders 4×4 supersampled. The fit is trained
     on jittered rays against box-averaged photos, and score.py samples pixel centres.
   - If train gains about as much as test's edges did (+0.49 on edges), part of the 36.3 against gsplat's 39.5 is
     that centre-versus-area mismatch, not a schedule that stops early.
   - The direct probe, if Book wants one: 5k more iterations from the 40k model with a fresh Adam at 5× the final
     rates (about 15 minutes). If train climbs more than 0.5 dB, the schedule binds; if test does not follow, it
     doesn't matter.
   - refine-cuda's 40.6 says capacity for train is there. I expect the schedule is not the lever (lever 3 below).

## The candidates, ranked

### 1. Per-vertex log-linear density

Each vertex carries a log density. Inside a tet, the log density is the barycentric interpolation of its four
vertices. Along a ray segment from entry to exit, sigma is then exp of a linear function, and its integral is
exact: tau = l (sigma_out − sigma_in) / ln(sigma_out / sigma_in), the logarithmic mean times the length (l sigma
when the two are equal). The colour stays per tet, so each segment still adds c (1 − exp(−tau)) and the
compositing is unchanged.

- **Why it targets edges.**
  - A boundary can sit anywhere inside a tet: where tau along the ray reaches about 1, which the two end
    densities set continuously. With constant density, a boundary sits on faces, and only more or moved
    vertices can shift it.
  - The density is continuous across faces and has about 6.6× fewer parameters than tets. That is the coupling
    GENERALISE.md found missing, applied to geometry, where the edge error is. Tetra-NeRF interpolates vertex
    features the same way (with an MLP).
- **Variant: per-corner.** Four log densities per tet, discontinuous across faces. This gives the sub-tet
  boundary without the coupling. It keeps one-tet-thick parts that a continuous field would blur, but it does
  not regularise.
- **Expected.** +0.5 to +2 dB on edges (about +0.4 to +1.7 test). This is a guess from the mechanism; nothing in
  our runs has measured it. If free check 1 says the edges are mostly generalisation, the coupling half carries
  it, and per-vertex beats per-corner.
- **Memory.**
  - Per-vertex: V log densities with gradients and Adam (16 B a vertex), about 2.4 B a tet, against the 16 B a
    tet of per-tet density. Net about −14 B a tet.
  - Per-corner: +48 B a tet, about +275 MiB at 6M. It fits at 6M under budget_mib 7200, or at about 5.6M under
    6800.
  - Per hit: the kernel needs the entry and exit barycentrics, which the corner-colour path already computes. I
    estimate 1.2 to 1.5× s/it (corner colour is 1.5×), so about 0.21–0.26 s/it: 40k in 2.4–2.9 h.
- **Code. 3–5 days, trusted code.**
  - The trainer's Composite, CUDA and torch, forward and backward. The logarithmic mean needs a series near
    sigma_out = sigma_in.
  - tetref and spec.py (reference/, frozen) to score it, plus the model format and calib again.
  - **A decision before any code.** Decision 14's artifact is a tet mesh with per-tet values. The "vertex" colour
    layout already exists in spec, so per-vertex values are not new to the format. Whether per-vertex density is
    allowed is Book's and the user's call.
  - A pure-PyTorch prototype in hqref/ (not tetref) is a day. It is enough for the ball gate, and nothing on the
    card needs it before the gate passes.
- **Ball gate.** The edge ball below, at equal tets: per-vertex and per-corner against per-tet constant density.
  It passes at +1 dB on test edges over 3 seeds, with held-out within 0.3 of test's gain.

### 2. A training-time field, baked to per-tet values (Radiance Meshes' route; GENERALISE.md lever 6)

During training, each tet's density and colour come from a multi-resolution grid queried at its centroid. At the
end the values are baked to per-tet, so the artifact is today's.

- **Why it targets edges.** Radiance Meshes is the published tet method within 0.3–0.5 dB of 3DGS. Its coupling
  comes from this field, not from per-tet freedom. Neighbouring small tets near an edge share grid cells, so a
  tet seen by few views is filled in by its neighbours. It does not move boundaries off faces.
- **Expected.** Unknown, possibly large. The paper's own numbers are with moving vertices. Our only measured
  coupling, the face-smoothness penalty (refine-jit-tv-lo: 28.25 against 29.36), cost 1.1 dB. That penalty
  penalised every face's density and colour differences uniformly, though, and a grid at several scales does
  not.
- **Memory.** The grid replaces the per-tet parameters and their Adam (about 208 B a tet) with the grid's: about
  16M entries × 2 features in float32 with Adam, about 0.5 GB. The per-step centroid queries over 6M tets are
  about 0.5 GB of activations more. Roughly a wash with today at 6M.
- **s/it.** 6M grid queries a step, forward and backward, in PyTorch without tiny-cuda-nn (no download): about
  +0.1 s/it, so about 0.28 s/it, 3.1 h for 40k. That is an estimate and needs measuring.
- **Code.** 2–4 days, hqref only (the bake writes today's model format). A day for the grid and its tests,
  the rest for refinement: new tets query the grid, so the transfer at re-mesh disappears, which simplifies it.
- **A decision before any code.** Whether the reference fit may train through a field (GENERALISE.md: Book's
  and the user's call).
- **Ball gate.** The edge ball: it passes at +1 dB on test edges over 3 seeds with held-out agreeing. On the
  ball the grid is small, so the gate shows the coupling's sign, not its lego size.

### 3. Corner (linear) colour, judged on edges

- **Why it might target edges.** A linear colour inside a tet can match a shading ramp, which the lego edge class
  partly is (stud rims, soft occlusion), with fewer tets. That would free tets for real boundaries. It cannot
  move a silhouette: density stays constant per tet.
- **Expected on edges.** −0.3 to +0.3 at equal memory (3M tets of corner against 6M of tet colour). The one
  measurement, refine-corner-lego at 1.2M on tetref, gained +0.1 to +0.2 over a tet-colour continuation, mostly
  on train. Free check 1 would say how much of the edge error is shading at all.
- **Memory.** About 1260 B a tet: 3.1M under 6800 (MEMO-capacity.md lever 1).
- **Code.** None for corner_at 9000 with max_tets 3M. About a day for corner colour from the start.
- **Ball gate.** The edge ball's shaded faces at equal memory (half the tets). It passes at +0.5 on edges, the
  bar for a config-only arm.
- **Verdict.** Not expected to reach +1 on edges. Worth its arm only as the cheap closing of the colour question,
  after levers 1 and 2's gates.

### 4. Learning rate and schedule

- **Expected.** 0 to +0.3 test. Train is not capacity-bound (refine-cuda: 40.6). Train at pixel centres is held
  down partly by the jitter objective (free check 2). And each earlier gain in train without regularisation
  (refine-cuda, refine-move: train 40.6 and 42.2) made test worse, not better.
- **Cost.** Config only: a cosine schedule to the same final rate is a few lines in fit.py.
- **Verdict.** Not an arm unless free check 2's probe shows train climbing more than 0.5 dB and test following.

### From the two papers, what else targets boundaries

- **Radiant Foam.** Moving sites (shelved for us after move5) and densification by positional gradient (needs
  moving vertices). Constant density and degree-3 SH. Nothing for fixed vertices.
- **Radiance Meshes.**
  - Moving vertices and error placement: both run, move5 and place-sum.
  - Linear colour: lever 3.
  - The training-time field: lever 2.
  - Its sub-tet geometry, like Radiant Foam's, comes from moving vertices, which is exactly what fixed vertices
    rule out. That is why lever 1 is the fixed-vertex substitute.

## A better gate: the edge ball

Today's ball is not a gate for edges:
- its photos are rendered from a 20k-tet mesh, so the truth's boundaries lie on tet faces;
- it is short (1440 iterations), so it is fitting-limited (train 29.0, held-out 27.0);
- it never memorises.

The edge ball should have lego's regime.

- **Scene.**
  - Analytic and ray-cast in numpy, no tet mesh: an opaque box, a second box rotated 30°, and a row of small
    cylinders ("studs") on the top face.
  - Each face is a flat colour with a sharp two-colour stripe, so there are colour edges as well as silhouettes.
  - Rendered at 8× and box-averaged, as Blender's photos are.
- **Views.** 64 px. 36 train views with 6 held out, and 16 test, on a sphere.
- **Fits.** Fixed vertices, log density, jitter, error placement, about 20k tets. Run long enough that train is
  flat, about 6000 iterations; that is about 10 minutes a fit on the CPU, to be measured.
- **Calibration before any lever is gated.** The base must show lego's signature:
  - edges at least 80% of test error;
  - a train–test gap on the edges of at least 3 dB;
  - 1.25× tets within ±0.2 on test edges (t75's null).
  If it doesn't show that signature, the scene is not a gate. I'd change the views (fewer of them, to bring the
  memorising regime on) before trusting it.
- **Cost.** Half a day for the ray caster, the harness (from scratchpad arm2ball.py) and errsplit on the ball's
  splits. Then minutes per lever per seed.

## Recommendation

1. **The two free checks.** About an hour of code, then card minutes. They decide whether lever 1's coupling half
   or its sub-tet half is the point, and they answer the schedule question.
2. **The edge ball.** Half a day, calibrated against t75 and place-sum before it gates anything.
3. **Lever 1 as a PyTorch prototype in hqref/ on the edge ball.** About a day.
   - If it passes, the trusted-code port (tetref, spec, the CUDA trainer) with Book's and the user's go, then
     one lego arm on the place-sum base.
   - Decision 14 needs a ruling before the port.
4. **Lever 2 on the edge ball, if lever 1 fails its gate or the checks say the edges are mostly
   generalisation.** It needs its own ruling on training through a field.

Lever 3 stays a config-only arm to run only after 1 and 2 have spoken. Lever 4 is not an arm.

## Results: the edge ball and lever 1's gate (2026-11-24)

Book approved the edge ball and lever 1's prototype. The user ruled on decision 21 (2026-11-24): the reference may
store density per vertex. All of this is CPU only. The code is in edgeball.py (the scene), lindens.py (the three
density layouts) and edgegate.py (the runs).

- **The scene.**
  - Analytic and ray-cast: a slab, a box turned 30°, six studs. Every face is striped, with Lambert shading.
  - Rendered at 8× and box-averaged to 48 px.
  - 36 train views on three rings (6 held out, edgeball.HOLD) and 16 test views on the same rings at other azimuths.
  - Two first tries did not fit, so I changed the scene before any lever ran:
    - With test views off the rings, the test views saw floaters no train view could.
    - With finer stripes, 38% of the pixels were edges and train was underfit (train ≈ test).
- **Calibration.** The base is fit.py's lego recipe: log density, jitter, error placement, refinement to 60k tets,
  6000 iterations. 3 seeds:
  - Edges are 88% of test error (81 to 95% by seed) and 98% of held-out error.
  - Edge PSNR: train 27.0, held-out 23.7, test 24.3. The train to held-out gap is 3.3 dB; train to test is 2.7.
  - 75k tets against 60k (1.25×) changes edges by +0.04 on test, +0.11 on held-out and +0.16 on train. That is
    t75's null.
  - So the scene shows lego's signature. The one criterion it misses is the edge gap on test, 2.7 against 3. It
    meets that criterion on held-out.
- **Lever 1.** Each layout is trained from scratch with lindens.fit_frozen on each base seed's final mesh (60k
  tets), with fit.py's loss, jitter, schedule and held-out views. "tet" is today's layout through the same
  renderer, so the comparison is between layouts, not renderers. Change against "tet" on the same mesh, mean ±
  s.e. over 3 seeds:

| layout | test edges | held-out edges | train edges | test | held-out |
|---|---|---|---|---|---|
| vertex | **+2.18 ± 0.13** | **+1.41 ± 0.26** | +1.44 ± 0.03 | +2.34 ± 0.09 | +1.41 ± 0.25 |
| corner | −0.74 ± 0.13 | +0.42 ± 0.30 | +1.25 ± 0.06 | −0.35 ± 0.09 | +0.42 ± 0.28 |

- **Per-vertex passes the gate** (+1 dB on test edges over 3 seeds, held-out agreeing). Every seed clears +1 on
  both test (+1.94 to +2.38) and held-out (+1.04 to +1.91).
  - Its test gain is larger than its held-out gain partly because it removes the test-only floaters. The outside
    class falls from 7–14% of test error to 1%.
  - It also lifts the inside class: test inside goes from about 33.5 to 34.9 dB.
- **Per-corner does not.** It fits train nearly as well (+1.25), gains little on held-out and loses on test. Its
  test inside class collapses (24–30 dB against 33–34), and its floaters grow (outside 14–16% of test error).
- **So the gain is the coupling, not the sub-tet boundary.** The boundary alone, per corner, buys train and
  overfits. The continuous field generalises. GENERALISE.md's diagnosis, that each tet is free and nothing ties
  it to its neighbours, holds for geometry.
- **What the ball does not answer.**
  - The meshes were refined under per-tet density. A lego arm needs refinement with vertex density: a new vertex
    takes the interpolated log density at its position, and the probe and the score read the vertex field. That
    is hqref work.
  - Lego's size of the gain: the ball's 60k tets over 30 views at 48 px is a smaller memorising regime.
  - The trainer's speed with per-hit barycentrics.
- **Next, after Book reads this.** The trusted port: tetref and spec (the per-vertex density layout, decision 21),
  the CUDA Composite's forward and backward, the model format and Part 2's format check, calib again. Then one
  lego arm on the place-sum base.
  - The crosscheck minimum and the warning under 75 dB (fit.py, in this commit) watch the new arithmetic against
    tetref's.
  - The free checks (b997c04) still run tonight. They are now context for lever 1, not a gate.

## Results: the free checks on lego (2026-11-25)

The free checks ran on logd-place-sum's lego model at 40k (mesh-05b0f3a4ac59, 6.0M tets, code b997c04). Results are
in reports/tet-campaign/hqref/refine-js-logd-place-sum-lego/edges/. They are context for lever 1; neither is a gate.

- **1. errsplit on train and held-out.** Pixel share / error share / PSNR per class:

| split | overall | edges | inside | outside |
|---|---|---|---|---|
| test (200) | 31.70 | .216 / .887 / 24.68 | .114 / .108 / 31.06 | .671 / .005 / 52.08 |
| train, fitted (25) | 36.26 | .221 / .935 / 28.26 | .114 / .065 / 36.97 | .665 / .000 / 78.46 |
| held-out (10) | 31.91 | .203 / .799 / 24.55 | .111 / .091 / 31.37 | .686 / .110 / 38.44 |

  - The edges are both. On the views it fits, train edges are 8.7 dB below train's own inside class, so they are
    not within 2 dB: the edges are partly representation. Held-out edges (24.55) sit at test's (24.68), 3.7 dB
    below fitted train: they are partly generalisation.
  - This is the edge ball's signature: train 27.0, held-out 23.7, a 3.3 dB gap. On the ball, per-vertex density
    lifted train edges by +1.44 and held-out edges by +1.41. Lever 1 acts on both halves, so the plan stands.
  - On held-out views, the outside class carries 11% of the error (38.4 dB), against 0.5% on test. A few floaters
    show only from the held-out cameras, whose views are not fitted. Removing them all would add +0.16 dB
    held-out. On the ball, per-vertex density removed most test-only floaters.
- **2a. Sampling on train views** (aliasing.py, k×k supersampled, box-averaged). Overall PSNR, then edges /
  inside / outside:

| subset | 1× | 2× | 4× |
|---|---|---|---|
| fitted (25) | 36.41; 29.04 / 37.18 / 75.85 | 36.91 (+0.50); 29.35 / 37.80 / 76.37 | 36.71 (+0.30); 29.22 / 37.66 / 76.40 |
| held-out (10) | 31.91; 24.55 / 31.38 / 38.44 | 32.50 (+0.58); 25.05 / 31.97 / 38.98 | 32.51 (+0.60); 25.08 / 32.03 / 39.06 |

  - About 0.5 dB of train's 36.3, against gsplat's 39.5, is pixel-centre scoring of a model fitted to pixel areas.
    It is not a short schedule. The other 2.7 dB is not explained by sampling.
  - On fitted views 2× beats 4×. One guess, not tested: the 400 px photos are 2×2 averages of the 800 px
    originals, so 2× matches their formation more closely. Held-out views don't show it.
  - Scoring stays at pixel centres. Whether a reference may be scored supersampled is a protocol question, not a
    lever. It would cost the render-speed task k² rays a pixel.
- **2b. The schedule probe.** 5k more iterations from model-040000 with a fresh Adam and constant rates
  (lr_final 1.0), at 5× and at 1× the final rates. Start: test 31.701, held-out 31.914, train 36.265.
  - x5: about −0.25 dB on test and held-out, and −0.6 on train, at 1k. It has not recovered by 5k (test 31.474,
    held-out 31.646, train 35.671).
  - x1: flat (5k: test +0.004, held-out +0.017, train +0.030).
  - Train does not climb at either rate, so the schedule does not bind, and lever 4 stays not an arm.
  - Each probe took 0.176 s/it. The fresh-Adam init (fit.py "init") works on the card. Crosscheck minimum: 93.9
    for x5, 99.5 for x1.
- **So.** Lego's edges are representation and generalisation in about the ball's proportions. The schedule is
  converged. Sampling explains a fixed 0.5 dB on any view. Lever 1's lego arm is still the next measurement.

## calib_vertex on the card (2026-11-25)

calib_vertex (c4f493e) ran on logd-lego's 40k model and 6.0M-tet mesh, with the vertex field as each vertex's mean
log sigma. Results are in reports/tet-campaign/hqref/calib-vertex/.

- **Correct.**
  - Forward: render_vertex against vdensity.render, psnr_min 106.6 (the per-tet control: 83.2).
  - Gradients: the fit's prefix mode, float, is at or under the float32 control on both views (vertex rel_l2
    1.99e-4 and 2.08e-4, against 2.11e-4 and 2.30e-4). So is double.
  - Kahan fails control, as it did in the per-tet calibrate (calib-2). Fits never use it.
- **Slower.** A training step costs 0.439 s against logd's 0.174 (2.53×). The estimate was 1.2 to 1.5×.
  - The kernel is unchanged; the cost is the torch work around it, per hit: the corner gather, the float64 end
    values, phi, and their autograd.
- **Bigger.** The peak rises +1376 MiB allocated and +1762 MiB reserved at 6.0M (259 B a band hit, against an
  estimated 140). Under the 6800 MiB budget, refinement caps lego at about 4.7M and ship at about 3M.
  - The arm refine-js-logd-vden was first sized at those caps. After the sanity pair (below) it runs at
    budget_mib 8200, which lets lego reach about 6M.
- **Render cost, for adoption.** Part 2's task is render speed, so the reference's per-hit cost is what the task
  starts from.
  - Per hit, a per-tet model loads one density. A per-vertex model loads four values (or one row per tet), needs
    the entry and exit barycentrics, and takes one exp and one expm1.
  - The 2.53× is a training step through unfused torch, not a render. A fused forward's cost is not measured. It
    is likely well under 2.53× but above 1×.
  - A fast renderer may also bake the field to per-tet density, within Part 2's 5% margin. How much of the gain a
    bake keeps is an open question for Part 2.

## The sanity pair on lego (2026-11-25)

The sanity pair ran on 2404d29. Both layouts trained from scratch for 40k on logd-lego's final 6.0M mesh
(mesh-42f95dbb006a), with no refinement and fit.py's lego recipe otherwise. Results are in
reports/tet-campaign/hqref/sanity-{tet,vertex}-lego/.

| layout | test 10k / 20k / 30k / 40k | held-out | train | test edges | test inside | test outside | s/it |
|---|---|---|---|---|---|---|---|
| tet | 31.173 / 31.591 / 31.751 / 31.825 | 31.896 | 36.340 | 24.73 | 31.43 | 46.28 | 0.178 |
| vertex | 32.534 / 32.794 / 32.891 / 32.930 | 33.189 | 37.304 | 25.62 | 32.18 | 55.10 | 0.444 |

- **The lever passes on lego: +1.105 test at 40k.** That is inside the memo's guess of +0.4 to +1.7.
  - Held-out gains +1.29 on all 10 views, and test improves on 96.5% of its 200 views (median +1.22, p10 +0.21).
  - Train gains +0.96, so the field fits lego better as well as generalising better. On the ball, train edges rose
    +1.44.
- **The gain is broad, not only on edges.**
  - Edges gain +0.89 dB and inside gains +0.75.
  - Outside gets much cleaner: 46.3 to 55.1 dB, and its error share falls from 1.9% to 0.3%. That matches the
    floaters the ball's per-vertex runs removed.
  - Edges still carry 89% of the error, at 25.6 dB, so they remain the target.
- **Vertex at 10k (32.53) beats tet at 40k (31.83).** That matters for fit-time budgeting at the freeze.
  - Vertex is 2.49× tet's s/it, so 10k vertex iterations cost about 4.4k s against tet's 7.1k for 40k.
  - A shorter vertex schedule may give up little. The 30k to 40k step adds only +0.04.
- **Memory.** Allocated peaks at 6686 MiB, at or under calib's 6749. Reserved is 7730 MiB with expandable segments.
  - The tet run's reserved 8424 MiB was without expandable segments: fit.py doesn't set it, and the sanity jobs
    didn't carry it. Its allocated peak is 5373.
  - The arm's budget_mib is 8200 (Book): about 6362 MiB for logd's refinement stage at 6.0M, plus calib's vertex
    excess of 1762.
- **Refit on the final mesh: a candidate for the freeze, not an arm.** sanity-tet's 31.825 is +0.19 over
  logd-lego's refined fit (31.638), trained on the same mesh. Held-out gains only +0.05 (31.896 against 31.847), so
  part of the +0.19 may be run-to-run noise. Before the recipe takes a refit pass, the gain needs a second scene or
  a second seed on lego. (Closed 2026-11-26: see "Refit on the final mesh: closed".)
- **Against the bar.** Lego's bar is 34.70, so the sanity vertex fit is 1.77 short. The lego arm (refine-js-logd-vden)
  refines with the vertex field on place-sum's recipe, so its mesh grows under per-vertex density rather than
  being inherited from per-tet.

## The lego arm: refine-js-logd-vden (2026-11-25)

The arm ran on 515de92: place-sum's recipe with per-vertex density, refined with the vertex field, at budget_mib
8200. Results are in reports/tet-campaign/hqref/refine-js-logd-vden-lego/.

| run | tets | test 10k / 20k / 30k / 40k | held-out | train | test edges | ms a frame |
|---|---|---|---|---|---|---|
| place-sum (per-tet) | 6.00M | … / 31.701 | 31.914 | 36.265 | 24.68 | 243 |
| sanity-vertex (fixed mesh) | 5.99M | 32.534 / 32.794 / 32.891 / 32.930 | 33.189 | 37.304 | 25.62 | – |
| vden | 5.04M | 32.483 / 32.775 / 32.849 / 32.878 | 33.226 | 36.959 | 25.62 | 268 |

- **+1.18 test over place-sum**, held-out +1.31. Edges are 25.62 (+0.94), inside 32.13, and outside 53.7 dB at
  0.4% of the error. The crosscheck minimum is 113.6 dB; there were no warnings.
- **An observation, not a lever.** At 5.04M tets, vden's train is 0.35 under sanity-vertex's at 6.0M, while test
  (−0.05) and held-out (+0.04) are about equal. With per-vertex density, the extra tets bought fit on the train
  views, not on new views. Tet count may matter less than it did per tet.
- **Why it stopped at 5.04M: the budget read a stale peak, not real demand.**
  - Every re-mesh's growth factor was min(1.4, budget / the stage's peak reserved), so 8200 / 6404 = 1.28.
  - From stage 1 to stage 5, peak reserved stayed at 6404 MiB while allocated was 3519 to 5089.
    reset_peak_memory_stats resets the peak to the current reserved, and the caching allocator kept the blocks of
    an earlier high-water mark (stage 0's coarse mesh, 26M hits a render).
  - The fix (fit.fresh_stage_memory): each stage starts by releasing the cached, unused blocks (empty_cache), then
    resets the peaks. So the stage's reserved peak measures that stage's own demand.
  - It changes nothing in runs whose growth never hit the budget. Runs that did hit it grow more from now on. Under
    logd, that includes ship: its stage reserved rose with allocated, so its cap is partly real.
- **What 6M would have needed.** Allocated grew about 690 MiB a million tets over stages 4 to 6, so about 6.5 GiB
  allocated at 6.0M. sanity-vertex measured 6686 allocated and 7730 reserved at 5.99M over 40k. That is under 8200,
  so with the fix, lego would reach max_tets.

## The ficus arm, and why its test falls after 10k (2026-11-25)

refine-js-logd-vden on ficus ran on 515de92. The 40k fit took 12,910 s wall and was not truncated. Re-meshes 1–5
grew at 1.4; re-mesh 6 stopped at max_tets with 5,974,630 tets, so the stale peak did not bind here.

| ficus, 40k | test | held-out | train | SSIM | LPIPS (vgg) | edges | inside | render |
|---|---|---|---|---|---|---|---|---|
| place-sum | 28.950 | 29.372 | 34.563 | 0.9717 | 0.0379 | 21.23 dB | 21.76 dB | 212 ms |
| vden | 29.821 | 30.130 | 34.204 | 0.9761 | 0.0286 | 22.04 dB | 23.08 dB | 226 ms |
| change | +0.87 | +0.76 | −0.36 | | | +0.81 | +1.32 | 1.07× |

- Edges still carry 90% of the error. The bar is 32.23, so ficus is 2.41 short.
- As on lego, train is lower and test is higher than place-sum's. The train–test gap is 4.38 dB, against 5.61.

**Test peaks at 10k.** Test runs 29.906, 29.869, 29.848, 29.821 at 10k, 20k, 30k, 40k. Held-out runs 29.910 to
30.130, and train 32.79 to 34.20. Book asked three questions (2026-11-25).

1. **Where the 10k-to-40k loss sits.** The class split at 10k cannot be made. prune_plan.py removed the 10k test
   render and model after the report copy. Only 40k's render and model are on the node.
   - Per view, the change averages −0.084 dB and 55% of views lose. It ranges from −2.70 (r_110) to +1.50 (r_168).
   - It comes in azimuth bands, because the test orbit's index runs in azimuth. Views 110–119 average −0.96 and
     80–99 average +0.5.
   - The worst views are r_108 to r_110 (about −1.8 to −2.7). At 40k, 40–46% of their error is inside the object,
     against 9.7% over the scene. Without the 10k split it can't be said whether that inside error grew late or was
     there at 10k.
   - Eval's errsplit-40k-views settles what that inside error is. On r_109 and r_110 it is a colour mismatch on the
     pot, not a floater: the body renders lighter and greyer with a silvery sheen, where the photo is dark bronze, and
     outside error is 0. These views are low and side-on, about 17° from any fitted camera, so view-dependent colour
     (sh1) is fitting too tightly there. That points at the sh1 penalty over density TV, if point 3's regulariser is tried.
   - Place-sum ficus has the same bands. The per-view changes of the two arms correlate at 0.63. Per-vertex density
     sits about 0.13 dB lower on that shared pattern, and still leads place-sum at 40k in every 10-view band
     (+0.26 to +1.65).
2. **Held-out rises while test falls: it is camera coverage.** camgap.py (1944d7d) ran on the node (CPU only) on
   both ficus arms and on vden lego.
   - Ficus's fitted cameras cover the whole sphere, with elevations −85° to +68° (median −4.6°). The test orbit
     sits at 7° to 47°. So the orbit gets about half the cameras' density: the gap from a test camera to its nearest
     fitted camera has a median of 11.6° and a maximum of 27.5°. Lego's fitted cameras cover only the upper
     hemisphere (9° to 89°), and its test gaps are 8.0° and 23.4°.
   - Held-out cameras are train-split cameras, drawn as the fitted ones are. Their gaps are smaller: median 8.7°,
     maximum 18.2°. A third of the test views (66) lie beyond 14.7°, where two held-out views are.
   - The change follows the gap:

     | 10k to 40k, by gap third | near | middle | far | Spearman with gap |
     |---|---|---|---|---|
     | vden ficus, test (1.1–8.9°, 9.0–14.7°, 14.7–27.5°) | +0.307 | −0.144 | −0.422 | −0.70 |
     | vden ficus, held-out (3.3–6.1°, 8.3–9.7°, 14.5–18.1°) | +0.335 | +0.269 | +0.017 | −0.59 |
     | place-sum ficus, test | +0.345 | −0.068 | −0.131 | −0.46 |
     | vden lego, test (0.3–6.2°, 6.2–9.7°, 9.7–23.4°) | +0.527 | +0.348 | +0.311 | −0.44 |

     Later iterations sharpen what the cameras see closely and lose a little where they don't. On ficus the far
     third goes negative; on lego every third still gains.
   - The worst views fit this. r_108 to r_110 sit at about 8° elevation, azimuth 119° to 126°, 15° to 18° from a
     fitted camera. The best, r_167 and r_168, are 1° to 3° from one.
   - The gap is not the whole story. On ficus the 10k PSNR also predicts the change (Spearman +0.72), and gap and
     10k PSNR are themselves related (−0.52). Partialling each on the other: gap −0.25, the 10k level +0.52.
     Far views start worse and lose more.
   - Per-vertex density's extra freedom shows up where coverage is thin. Its far-third drift is −0.42, against
     place-sum's −0.13; the near thirds match (+0.31, +0.35).
3. **Levers the evidence fits, without test selection.**
   - The held-out far-gap figure (the far third's mean PSNR at 40k, reported next to held-out from now on; camgap
     gives it per third) is 29.28 for vden ficus and 28.61 for place-sum (+0.67), against the held-out means of
     30.130 and 29.372. On test the far third is 28.85 and 28.15. Vden lego's is 30.65 against 33.226.
   - Held-out shows the slope on its own: its gain shrinks from +0.335 to +0.017 across its gap thirds. So a
     held-out check can see the effect. It can't measure the far regime well, though: three held-out views lie at
     14.5° to 18.2°, and none past 18.2°, where test reaches 27.5°.
   - A regulariser against view-specific detail where cameras are sparse matches the evidence: a small density TV
     on the vertex field, or a sh1 penalty. Judge it on held-out views and the far third's held-out change. It
     targets the far-third drift, a few tenths of a dB on a third of the views, about 0.1 dB overall. That is small
     against the 2.41 dB gap.
   - A lower max_tets for ficus is not supported. Every snapshot uses the same 5.97M-tet mesh (growth ends at
     9,000 iterations), so the drift is over iterations, not tet count.
   - A shorter schedule would cost ficus nothing on test (10k is 29.906 against 29.821) and would cut fit time to
     about a quarter. On lego it loses 0.40 (32.483 against 32.878). It is a cost lever, not a quality one, and
     choosing it per scene from test would be test selection.
   - None of these is an arm ahead of the edges: 90% of ficus's error.

## The drums arm (2026-11-26)

refine-js-logd-vden on drums ran on 515de92. The 40k fit took 16,063 s wall and was not truncated
(crosscheck_min 106.70).

| drums, 40k | test | held-out | train | SSIM | LPIPS (vgg) | edges | inside | render |
|---|---|---|---|---|---|---|---|---|
| place-sum | 24.961 | 25.705 | 28.491 | 0.9364 | 0.0711 | 18.46 dB | 22.05 dB | 269 ms |
| vden | 25.450 | 26.087 | 28.392 | 0.9436 | 0.0569 | 18.91 dB | 22.73 dB | 292 ms |
| change | +0.49 | +0.38 | −0.10 | | | +0.45 | +0.68 | 1.09× |

- The bar is 25.78, so drums is 0.33 short, the closest of the three. Edges carry 86% of the error.
- The gain is broad: vden leads place-sum on 96% of test views and in every 20-view band (+0.24 to +0.73). Outside
  error falls too (54.13 dB against 49.53), as on lego.
- As on lego and ficus, train is a little lower and test higher than place-sum's.
- **The stale peak capped drums.** All six re-meshes stopped at "budget": growth 1.396, then 1.317 five times, with
  the reserved peak stuck at 6,224 MiB while allocated peaks ran 3,344 to 5,359. The final mesh has 5,567,238 tets
  against place-sum's 5,997,979. Lego at 5.04M said the cap costs little; drums at 5.57M doesn't test that. Ship on
  b13c970 is the first run without it.
- **No late drift.** Test rises monotonically: 25.403, 25.426, 25.443, 25.450. Per view the change averages
  +0.046, and it correlates with place-sum's at 0.84.
  - camgap: drums's fitted cameras cover the upper hemisphere (elevation 7° to 88°), as lego's do. Test gaps have
    a median of 7.9° and a maximum of 22.1°.
  - The change still follows the gap (Spearman −0.63), but the far third barely moves: +0.206, −0.004, −0.064 dB.
    Ficus, at −0.42, stays the outlier: of the three, the one scene whose fitted cameras cover the whole sphere.
  - Held-out gaps reach only 8.9°, so the held-out far third (8.3° to 8.9°, 26.38 dB) is not far. On drums the
    far-gap figure says little.
- errsplit, 10k against 40k: edges 18.87 to 18.91 dB, inside 23.02 to 22.73 (share .133 to .142). The 40k gain is
  at the edges; inside gives back 0.29 dB, which is small and shows no floater (outside stays at 0.1% of the error).

## Adoption summary (for Book and the user)

- **The change.** Density is stored per mesh vertex, as a log value. Inside each tet it is log-linear, from the
  barycentric interpolation of the tet's four vertices, and a ray segment's optical depth is exact:
  tau = L·exp(l_in)·phi(l_out − l_in). Colour stays per tet. Decision 21 (the user, 2026-11-24) allows it.
- **Lego, at 40k.** test 32.878 (place-sum 31.701, +1.18), held-out 33.226 (+1.31), train 36.959. Edges are
  25.62 dB (+0.94).
  - The gain is broad: inside +1.07 (32.13 against place-sum's 31.06), and outside floaters are nearly gone.
  - Lego's bar is 34.70, so it is still 1.82 short. Edges still carry 89% of the error.
  - Ficus and drums ran on 515de92, so lego, ficus and drums share one recipe and one cap behaviour (the stale
    peak). Lego stopped at 5.04M and drums at 5.57M; ficus reached max_tets. Lego says the cap costs little under
    per-vertex density.
  - Ship ran on the second GPU (r3, 192d5d4, under fresh_stage_memory and the measured-overhead guard), so its tet
    count is not directly comparable to the other three's.
- **Ficus, at 40k.** test 29.821 (place-sum 28.950, +0.87), held-out 30.130 (+0.76). Edges +0.81 dB, inside
  +1.32. The bar is 32.23, so it is 2.41 short. Fit wall 12,910 s against 5,818 (2.22×); render 226 ms against 212.
  - Test peaks at 10k (29.906) and drifts −0.085 by 40k. The drift is camera coverage: ficus's fitted cameras
    cover the whole sphere, so the test orbit is sparsely seen, and late iterations lose on its far views. It is
    shared with place-sum and doesn't change the adoption case (see the ficus section).
- **Drums, at 40k.** test 25.450 (place-sum 24.961, +0.49), held-out 26.087 (+0.38). Edges +0.45 dB, inside
  +0.68. The bar is 25.78, so it is 0.33 short. Fit wall 16,063 s against 6,981 (2.30×); render 292 ms against 269.
  No late drift (test rises at every snapshot).
- **Ship, at 40k (r3).** test 29.523 (place-sum 28.912, +0.61), held-out 29.565 (+0.47), SSIM 0.8924 (+0.0049).
  The bar is 30.58, so it is 1.06 short. Unlike the other three, most of ship's gain is outside: +3.83 dB (31.54 to
  35.37), and the floaters' share of the error halves (21.6% to 10.9%). Edges gain +0.39, inside +0.17. See "Ship r3".
- **Three scenes together.** Test +1.18, +0.87, +0.49 and held-out +1.31, +0.76, +0.38 (lego, ficus, drums). The
  gain is positive in every view band of every scene. Edges, still 86–90% of the error, gain +0.45 to +0.94 dB.
- **Cost.**
  - Training: 0.444 s/it against 0.178 at 6M (2.49×). This is unfused torch per-hit work around the unchanged
    kernel. The 40k lego fit took 15,043 s wall, against place-sum's 6,901.
  - Fit wall on the three scenes: 2.18×, 2.22×, 2.30× place-sum's.
  - Vertex at 10k already beats per-tet at 40k (sanity pair: 32.53 against 31.83), and the arms say the same on
    all three scenes. Vden's 10k snapshot against place-sum's 40k: test 32.483 / 31.701, 29.906 / 28.950,
    25.403 / 24.961, and held-out 32.693 / 31.914, 29.910 / 29.372, 26.041 / 25.705. Wall to that snapshot:
    3,612 / 6,901 s, 2,941 / 5,818, 3,712 / 6,981, about half. A shorter vertex schedule is a cost option that loses
    0.40 on lego against vden's own 40k and nothing on ficus; fixing one schedule for all scenes is not test
    selection.
  - Memory: about +1.4 GiB allocated at 6M (259 B a band hit). Budget 8200 fits lego's 6M on the 11 GiB card.
    Ship's cap under per-vertex density is not measured.
  - Render, the reference scorer (torch, not the fast kernel): 268 ms a frame at 400 px with 5.04M tets, against
    place-sum's 243 at 6.0M. That is about 1.1× a frame, and roughly 1.3× a tet.
- **Open for Part 2.** Part 2's task is render speed against this reference, so the reference's per-hit work is
  the task's starting point.
  - A per-vertex model reads four values a tet instead of one, needs the entry and exit barycentrics, and takes
    one exp and one expm1 a hit.
  - How much that costs in a fused renderer is not measured. Nor is how much of the +1.2 dB survives baking the
    field to per-tet density (an approximation Part 2's 5% margin may allow).
- **Adoption, when Book and the user take it.** tetref and spec get the per-vertex density layout (vdensity.py is
  the staged form, with its oracle), the artifact format adds the density "vertex" layout, and calib and Part 2's
  format check are re-run. All of it lands in the high-quality reference's new freeze (decision 19).

## The port plan: per-vertex density into reference/ (decision 22, for Book's review; no code yet)

Decision 22 (the user, 2026-11-26): the reference recipe is refine-js-logd-vden at 40k. Nothing under reference/
moves before the new Part 2 freeze (decision 19); all of this lands inside it. Every file named below that is in
freezepkg's MEASURED_FILES or MEASURED_DIRS (tetref, start, start2, artifact, preparechild, renderchild, candidate,
prepare, renderqual, bench) is a new freeze by definition. Line references are to today's tree.

**The layout.** Per scene: vertices [V, 3], tets [T, 4], neighbors [T, 4], `vertex_log_density` [V] float32 (log
sigma, clamped to [−30, 30] before interpolation) and `sh` [T, 4, 3] float32. In a tet, l is the barycentric
interpolation of its corners; a segment's optical depth is L·exp(l_in)·phi(l_out − l_in); colour and compositing
are unchanged. hqref/vdensity.py is the staged form, with its oracle.

### Decisions before code

1. **Can a candidate's artifact be in either density layout?** I propose yes. A candidate's prepare may bake the
   field to per-tet density, judged like any other approximation by renderqual under the 5% margin. The size cap
   then has to admit both:
   - a per-tet artifact is 12V + 84T bytes, a per-vertex one 16V + 80T;
   - at V ≈ T/6.6, the per-tet one is about 4% larger;
   - so a cap of the reference's own size would refuse an honest bake.
   I propose the cap be size(V, T) in the per-tet layout, the larger of the two.
2. **start2: a native path, or a bake in its prepare?** I recommend native, so the campaign starts from the
   reference model as it is, and the speed denominator is measured on that model. Baking stays a candidate's own
   choice, measured under the margin. The bake option is cheaper (a Python function in start2's prepare, no CUDA)
   but makes Part 2 start from an approximation.
3. **Is honest in Part 2's scope?** Its forward path is the render campaign's "correct, untuned" baseline, and its
   backward is the fit campaign's. If Part 2 records it, it needs the native path both ways (the backward scatters
   dτ/dl_in and dτ/dl_out to four vertices). If Part 2 doesn't record it, it stays per-tet and is marked so.
4. **The format name.** I propose MODEL_FORMAT stays "aos-ch13-tet-1", with a meta "density" key of "tet" or
   "vertex". A missing key means "tet", so Part 1's frozen models still load. The alternative is a new
   "aos-ch13-tet-2" for vertex models only.
5. **The margin and the bake (a question for Part 2, not the port).** Resolved by decision 24; see "Decision 24" below.
   - The 5% margin in PSNR is about 1.5 to 1.6 dB at lego's and ficus's levels.
   - A per-tet model trained on the same mesh is about 1.1 dB under vden (the sanity pair). A bake followed by a
     per-tet re-fit in prepare would likely land inside the margin.
   - So Part 2 candidates could discard most of vden's gain and still pass. If that is not intended, the margin
     needs restating against the reference's level before the freeze.
   - The bake measurement below says how much a plain bake keeps.
6. **Colour coupling (the next-levers section, lever 1).** If a per-vertex colour layout is to follow, its ruling
   should come before the port, so tetref, the format and start2 change once.

**Rulings (Book, 2026-11-26).** D1, D2 and D4 accepted as proposed. D3: honest is in scope, native forward and
backward (the correct, untuned baseline renders the reference as it is). D5 goes to the user with the bake numbers
in hand. D6: Book is asking the user. Order: the bake measurement first, then lever 1's ball code; the refit on
drums's final vden mesh runs after ship; the sh1 penalty waits.

### What changes, file by file, with its tests

| # | component | change | size | tests |
|---|---|---|---|---|
| 1 | tetref/spec.py | an oracle for the vertex layout: vdensity.oracle_render's route through segment_barycentric(full=True) (:90); the docstring's "constant in a tet" | ~40 | move VDensityTest's oracle cases into test_tetref SpecTest: equal corners equal the per-tet oracle; a one-tet ramp against a fine numeric integral; the clamp |
| 2 | tetref/vectorized.py | render() switches on the layout (:291 reads params["density"]); the vertex branch is vdensity.render's: planes=True, plane_barycentrics (:158), end_logs, segment_tau in float64, the same scan; tet colour only | ~60 | VectorizedTest: vertex against the spec oracle on small meshes; per-tet unchanged byte for byte (the hash of a fixed render); a vertex model with equal corners equals the per-tet render of the same sigma |
| 3 | tetloop.py | save_model takes either layout (today it requires density, :96–104) and writes meta density; load_model checks keys against meta (today it checks only format and colour, :107, and would load a file with no density at all) | ~20 | ModelFormatTest: vertex round trip; refusals (both keys, neither, a [T] vertex array, a meta and key mismatch); a Part 1 file without the meta key loads as tet |
| 4 | artifact.py | PARAMS by layout, {density: [T]} or {vertex_log_density: [V]}, plus sh [T, 4, 3]; check() admits exactly one layout, checks shapes, dtype and finiteness, and that the vertex values lie in [−30, 30]; size(V, T, layout); the docstring | ~40 | FormatTest: the vertex reference model passes, with bytes and max_bytes; refusals (mixed keys, a [T] vertex array, an out-of-range value, a NaN); a baked per-tet artifact of a vertex model passes under decision 1's cap |
| 5 | scorechild.check_model, gatefit.model_bytes | the key set, (V,) shape, meta density, the recipe rule (:38–50); the cap 4V + 48T + 1 MiB in place of 52T + 1 MiB (gatefit :99) | ~15 | ScoreChildTest: the vertex model passes; the per-tet refusals still refuse; the photo bar path (photobar → gatefit.score → scorechild) on a vertex model |
| 6 | preparechild.py, candidate.py, README | the model dict carries vertex_log_density [V] for a vertex reference (preparechild :51–55); the prepare contract and artifact list (README :39–40, :53, the "84 a tet" note, "constant-density segments" at :85); candidate.py's docstring | ~15 + docs | PrepareTest: a vertex model through prepare to a checked artifact, both by passing it on and by baking |
| 7 | renderchild.py | the tetref branch loads either layout (:54 reads z["density"]) | ~8 | through renderqual's and bench's existing child tests, with a vertex fixture |
| 8 | freezepkg.py | no new logic: assemble's cap (:302) takes the layout; part2()'s max_bytes (:402) follows decision 1 | ~5 | Part2Test: max_bytes on a vertex freeze |
| 9 | start (startpkg.py) | regenerated from the new tetref; its prepare and load pass the field (__init__ :17–24; startpkg's INIT template :38–45) | ~10 | StartTest; ChildrenTest.test_the_start_package_renders_as_tetref on a vertex model |
| 10 | start2, Python | the cull bound becomes exp(max corner l)·max_edge (_keep_mask :47); the cull compacts tets only, so the [V] field is never re-indexed (load :59–68) | ~20 | a CPU test that the cull keeps every tet a ray can darken on a vertex model |
| 11 | start2, CUDA | fast.for_mesh stores the face heights (:51); the walk (candidates.cu :302, segment :83) already holds each face's room and nd in registers, so it computes λ_in and λ_out, gathers the four l, and writes τ into o_len; composite (:129) reads τ in place of sigma[stet]·slen. No workspace change | ~80–100 | new: start2 against tetref on vertex and per-tet models, on the card (none exists today; start2 is pinned only by its hash); re-pin test_photobar's start2 tree hash; test_preflight's patch anchors |
| 12 | honest (if in scope) | barycentrics in the double-precision walk (it has room, normals and corners, not heights); the forward's τ; the backward scatters to four vertices (render.cu :280, :314, :320) | ~80–150 | test_honest's KernelOnCpuTest with a vertex model; gradients against tetref's float64 autograd |
| 13 | simplify, meshstats, guardcal, distillchild | simplify re-indexes the field with `used` (:121), so a surviving vertex keeps its value; meshstats' cull bound (:150) and soup cap (:159); guardcal saves the layout; distillchild needs a vertex fitter, the hqref trainer's vertex path through tetloop.render_params | ~60–120 | test_simplify, test_meshstats, test_guardcal's DistillChildTest on vertex fixtures |
| 14 | make_workflow.py, preflight.py | the TASK text ("a density and SH per tet", :101–113, :158); preflight's attack cases that write model["density"] (:104–175) | ~20 | test_preflight |
| 15 | gradcheck, gradchild, graddiag, renderdiff | Part 1 only: stay per-tet, marked so. gatefit's freeze mode imports gradcheck.sample_params (:259); if the Part 2 freeze uses that mode, it samples a vertex field | 0–10 | – |
| 16 | calib | hqref/calibrate.py and calib_vertex, re-run on the freeze's code against the new tetref | 0 | a card run, about 15 minutes |

The fitter itself (fit.py, trainer.py with render_vertex, refine.py, the CUDA kernel) moves into the reference at
the freeze anyway (DESIGN.md, decision 19). Per-vertex density adds trainer.render_vertex, vdensity's maths and the
refinement's interpolated new-vertex values to that move. Their tests are VDensityTest, VertexTrainerTest and the
refine transfer tests, which move with them.

### Decision 24: the photo bar becomes an offset (the user, 2026-11-26)

Part 2's quality bar, per scene on the 200 test views: mean PSNR at least the reference's − 0.5 dB, and mean SSIM at
least the reference's − 0.01. This replaces 0.95 × each from the new Part 2 freeze on. It changes inside the freeze,
together with the per-vertex port, not before.

Where the 0.95 lives today:

| file | what carries 0.95 | change | tests |
|---|---|---|---|
| reference/photobar.py | BAR = 0.95 (:31); psnr_min = BAR × psnr, ssim_min = BAR × ssim (:71–72); the report's "bar" (:52) | PSNR_DROP_DB = 0.5 and SSIM_DROP = 0.01; psnr_min = psnr − 0.5, ssim_min = ssim − 0.01; "bar" becomes {"psnr_db": 0.5, "ssim": 0.01} | test_photobar (:42–43): the offsets on its fixture, and the report's bar field |
| reference/guardcal.py | BAR = 0.95 (:73); scene["bar"] (:210); its report's text (:284, :308) | the same offsets, from photobar's constants, so the two can't disagree | test_guardcal (:149–152) |
| reference/freezepkg.py | the docstring's "0.95 x each" (:44); photo_block (:345) only checks 0 < psnr_min < psnr and 0 < ssim_min < ssim | the text; photo_block also checks psnr − psnr_min = 0.5 and ssim − ssim_min = 0.01 (to rounding), so a bar measured under the old rule is refused | test_freezepkg (:318–320, :359): the fixture's rows and the new refusal |
| reference/renderqual.py | text only: the docstring (:34) and a message (:305); it reads psnr_min and ssim_min from photo.json | the text | none beyond its existing ones |
| reference/README.md | :94, "at least 0.95 x the reference model's own" | the offsets | – |
| campaign/make_workflow.py | the agents' TASK text (:118), "at least 0.95 times the reference model's" | "within 0.5 dB PSNR and 0.01 SSIM of the reference model's" | any test that pins the TASK text or its hash |

- gatefit.py does not carry it. Its quality bar is Part 1's fit gate, mean − max(margin, 3 sd), and it stays.
- photobar, renderqual, freezepkg and the README are measured or frozen files, so the change is a new freeze by
  definition. That is the one the port lands in.

**What the bake measurement says under it** (PSNR binds; every bake's SSIM is within 0.01):

| scene | volume bake | centroid bake | refit 5k |
|---|---|---|---|
| lego | −1.48, fails | −1.00, fails | −0.46, passes by 0.04 (still rising at 5k) |
| ficus | −0.18, passes | −0.05, passes | −0.26, passes |
| drums | −0.34, passes | −0.18, passes | −0.09, passes |

So on lego, a candidate that bakes needs a refit in its prepare to pass, and a 5k one barely does. Ficus and
drums pass with a plain centroid bake. A baked start2 would fail lego outright, which is one more reason for D2's
native path.

### The bake, measured before the freeze (hqref only, no reference change)

A bake function in hqref: per-tet sigma as the tet's volume-mean of exp(l), which has a closed form (a divided
difference over the four corners, with a series for near-equal corners), written as density = softplus⁻¹(sigma).
Then score.py on the three vden 40k models, the bake as is, plus an optional short per-tet re-fit from the bake (5k
iterations).
- Code: about half a day, with tests: the closed form against Monte Carlo, and equal corners being exact.
- Card: scoring only, about 10 minutes a scene, plus about 30 minutes a scene for the re-fit.
- What it answers: decision 5, how much of vden's gain the cheapest candidate keeps, and whether start2's native
  path is worth its cost against a bake.

### Work estimate

| step | days |
|---|---|
| the bake measurement (hqref) | 0.5 |
| tetref and spec (1, 2) | 0.5 |
| the format chain (3 to 8) | 1 |
| start (9) | 0.25 |
| start2, Python and CUDA, with its card test (10, 11) | 1.5 to 2 |
| the guard tools (13) | 1 |
| the campaign text and preflight (14) | 0.25 |
| node checks: calib, start2 against tetref, a freeze dry run | card about 1 to 2 h; my time 0.5 |
| honest (12), if in scope | 1 to 1.5 |

About 5.5 to 6 days without honest, and 6.5 to 7.5 with it. All of it lands together in the new freeze. Order:
- the bake first (it informs decisions 2 and 5);
- then tetref and spec, the format chain, start, start2;
- then the guard tools and the text;
- the node checks last.
Each step gets its own commit, sha to Book, and nothing syncs before Book confirms.

## Next edges levers on top of vden (2026-11-26, for Book's review)

Book's ask: the bar is unmet on every scene so far. Rank the next edges levers on top of per-vertex density (decision
22) by evidence, with the card cost of each, and use the ball first where it can screen a lever cheaply.

**Where vden leaves us.**

| scene | test 40k | bar | short | edges' share of error | edges dB |
|---|---|---|---|---|---|
| lego | 32.878 | 34.70 | 1.82 | 89% | 25.62 |
| ficus | 29.821 | 32.23 | 2.41 | 90% | 22.04 |
| drums | 25.450 | 25.78 | 0.33 | 86% | 18.91 |

At those shares, closing the gap takes about +2.1 dB on lego's edges, +2.7 on ficus's and +0.4 on drums's. Ship
lands today.

**What the evidence says so far.**
- The one lever that moved edges by about 1 dB tied neighbouring tets together (per-vertex density). The sub-tet
  boundary alone (per-corner density) bought train and lost on test (ball: −0.74 on test edges).
- With density coupled, colour is the only quantity still free per tet. On the inside class, vden still leaves
  10–14% of the error on ficus and drums. Ficus's worst late losses are a colour mismatch (the pot's sh1).
- More tets bought train, not test, under vden: lego at 5.04M matched sanity-vertex at 6.0M on test and held-out.
  Ship on b13c970 is the clean test of that.
- The schedule is converged (the probe) and sampling is a fixed 0.5 dB (aliasing.py).

**The ranking.**

1. **Couple colour: per-vertex colour on top of per-vertex density.** spec already defines the "vertex" colour
   layout (vertex_sh [V, 4, 3], linear inside a tet), so the format has a precedent.
   - Why first: it applies the same coupling that worked, to the one free quantity left. It also targets ficus's
     pot and the inside class.
   - The risk is blur. A colour edge inside a tet becomes a ramp, and per-tet colour allowed a jump at every face.
     The ball's striped faces measure exactly this.
   - The maths is new. spec's linear colour assumes constant density in the segment (linear_segment's A and B).
     With log-linear density and linear colour, the segment integral has no elementary closed form, so it needs
     a quadrature (for example 4 to 8 sub-segments, each with constant colour and exact tau) or a series. The
     prototype would measure the quadrature's error against a fine reference.
   - **Ball screen (CPU, no card).** lindens.py gains a "vertex colour" option, about a day with tests. Then 3 seeds
     on the base meshes (minutes to tens of minutes a fit on the Mac). The gate is lever 1's: +1 dB on test edges
     over 3 seeds, held-out agreeing. A softer pass worth reporting: +0.5 on edges with inside up.
   - **Card, if it passes.** The trainer's per-hit torch work grows again, from four gathered values per hit to
     four values plus four SH sets, and the quadrature. My guess is 1.3 to 1.8× vden's 0.444 s/it, so a 40k arm is
     about 5 to 8 h per scene, against vden's 3.6 to 4.5. Memory is about +0.6 GiB at 6M (it trades [T, 4, 3]
     for [V, 4, 3] parameters, but the per-hit SH gather grows).
   - **A ruling first.** It changes the adopted format again (decision 22 adopted per-vertex density with per-tet
     colour). It is the user's call before any card time, and should be settled before the port (below), or the
     port is done twice.
2. **A training-time field for colour (lever 2), baked to the adopted format.** A multi-resolution grid queried at
   the tet centroids gives per-tet colour, coupled at several scales without per-vertex colour's ramp. It is baked
   at the end, so the artifact stays decision 22's.
   - Evidence: the published tet method nearest 3DGS (Radiance Meshes) couples through such a field. Our only
     uniform coupling (face TV, refine-jit-tv-lo) cost 1.1 dB, but it penalised every face equally.
   - **Ball screen.** About 2 days of hqref code (the grid, its tests, the bake). Then 3 seeds. On the ball the grid
     is small, so the screen shows the coupling's sign, not lego's size.
   - **Card.** An estimated +0.1 s/it over vden, so about 4 to 5 h per scene for 40k, with about +0.5 GB for the
     grid and its Adam state.
   - **A ruling first.** Whether the reference may train through a field (GENERALISE.md lever 6). The artifact
     doesn't change.
   - Second, not first: it is costlier to build, and it keeps per-tet colour's freedom at the tet scale, which is
     where the edges are.
3. **Secondary: refit on the final mesh.** sanity-tet beat its own refined fit by +0.19 on test, but only +0.05 on
   held-out. Under vden the pair is even: sanity-vertex 32.930, vden 32.878 at fewer tets.
   - It needs a second scene or seed before the recipe takes it. The cheapest test is sanity-vertex on ficus's or
     drums's final vden mesh. That needs no code: the sanity arm exists. It is one fit, about 4 h of card.
   - Expected 0 to +0.2. The ball can't screen it, since it is about schedule and run-to-run noise at lego's scale.
4. **Secondary: an sh1 penalty, for ficus.** It targets ficus's far-orbit colour drift (the pot, about 17° from any
   fitted camera).
   - Expected about +0.1 on ficus overall. Its cost is the far third's −0.42 from 10k to 40k, on a third of the
     views.
   - Code: a few lines in fit.py's loss plus a test. Card: one ficus arm, about 3.6 h.
   - The ball can't screen it: the ball is Lambert, so it has no view-dependent colour to overfit. Held-out can
     only partly judge it: ficus's held-out far third is 3 views at 14.5° to 18.2°.
   - It belongs after 1 or 2. If colour is coupled, the pot's drift may go with it.

**Not levers now.**
- More tets beyond 6M. The vden observation says extra tets buy train; ship's run will confirm or refute.
- The schedule (converged) and sampling (scoring protocol, not the model).
- Corner colour, lever 3. On lego it gave +0.1 to +0.2, mostly train, and per-corner density failed the ball.
  Coupling, not sub-tet freedom, is what generalises.
- Moving vertices: shelved (Book).

**Honest expectation.** Lever 1 gave +0.9 to +1.2 on lego and ficus. A colour coupling of the same size would bring
drums over its bar and lego to within about 1 dB. Ficus would still be about 1.5 short. Nothing in the evidence
closes lego and ficus fully. If 1 and 2 both fall short, the bar against the cost (decision 20) is Book's and the
user's question, and so is whether the Part 2 freeze waits.

**Order I propose.**
1. The colour-coupling ruling, asked together with the port plan, so the port is done once.
2. The ball screens of 1 and 2: CPU only, in parallel with the port's first steps.
3. Any card arm only after a ball pass: one lego arm first, then ficus, drums, ship.
4. Refit and sh1 as one-scene card fits in idle card time. Refit needs no code; sh1 needs a few lines in fit.py's
   loss.

## Lever 1 (per-vertex colour) on the edge ball (2026-11-26)

Decision 23 (the user, 2026-11-26): colour may go per vertex. lindens (29ca0c3) renders spec's "vertex" colour
layout under log-linear density with the colour term exact (e1s; no quadrature). The screen ran on the Mac CPU.
Book has since ruled that ball screens go to the node's CPU through eval, and this one was let finish.

**Setup.** On each calibrated base mesh (eb4 b60, seeds 0–2, about 60k tets), per-vertex density was trained from
scratch for 6000 iterations in two variants: with per-tet colour (the vden control) and with per-vertex colour.
- The control reproduces the earlier lever-1 rows exactly (seed 0 test 31.122).
- lindens.edge_parts splits the edges class into rim (within EDGE_RADIUS of the silhouette) and interior (the
  stripes and shading edges inside the object).
- On the ball, rim is 79% of the test edge pixels and 88% of the edge error.

**Change, per-vertex colour against per-tet colour, both over per-vertex density** (mean ± s.e. over 3 seeds, dB):

| part | overall | edges | rim | interior (stripes) | inside |
|---|---|---|---|---|---|
| test | +0.43 ± 0.11 | **+0.43 ± 0.12** | +0.31 ± 0.13 | +1.44 ± 0.01 | +1.81 ± 0.27 |
| held-out | +0.43 ± 0.09 | **+0.41 ± 0.08** | +0.32 ± 0.08 | +1.55 ± 0.06 | +2.19 ± 0.24 |
| train | +0.08 ± 0.12 | +0.08 ± 0.12 | +0.01 ± 0.14 | +0.81 ± 0.04 | +0.98 ± 0.24 |

- **It fails lever 1's gate** (+1 dB on test edges over 3 seeds). Test edges gain +0.43 (+0.21 to +0.61 by seed),
  and held-out agrees (+0.41).
- **No colour-edge blur. The opposite.** The stripes gain +1.44 on test and +1.55 on held-out, on every seed
  (s.e. 0.01 and 0.06). The flat insides gain +1.8 and +2.2. A linear colour inside a tet did not smear the
  stripes; coupling the colour fixed them.
- **The gain is generalisation.** Train moves +0.08 overall while test and held-out move +0.43. This is the same
  signature as per-vertex density on the ball.
- **The rim barely moves** (+0.31). The silhouette is geometry, which per-vertex density already couples. On the
  ball, the rim is most of the edge error, so the edges class gains little.
- **Cost.** About 2.4× a fit on the CPU (about 1,880 s against 790 s). The card's cost is not measured.

**What the ball can't say: lego's interior share.**
- The ball's edges are mostly silhouette: thin studs, and boxes against white.
- Lego's edges are mostly the object's detail (MEMO-edges: stud rims, gaps between bricks, the tracks).
- If the ball's rim and interior gains carry over, lego's edge gain depends on the interior share s of its edge
  error:

  | s | 0.12 (the ball) | 0.3 | 0.5 | 0.7 |
  |---|---|---|---|---|
  | edge gain (dB) | 0.43 | 0.62 | 0.84 | 1.07 |

  On top of that, lego's inside class (about 11% of its error) would gain something like the ball's +1.8.
- That share is a free measurement. errsplit now reports edge_parts for every renders file (this commit). Re-running
  errsplit on the three vden 40k test renders already on the node takes CPU minutes and no fit.

**Proposed next, for Book.** errsplit's edge_parts on vden's 40k test renders (lego, ficus, drums) via eval, CPU
only. If the interior share is at least about 0.5 on lego, the projected edge gain is about 0.8 dB, about 0.9 test
with the inside gain. That would justify measuring s/it and memory as calib_vertex did, then a lego card arm. If
the share is near the ball's, lever 1 stops here, and lever 2 (a colour field) has the same problem: the rim is
geometry.

### Lego's interior share, and the projection (2026-11-26)

eval ran errsplit's edge_parts (07c710f) on the 40k test renders of the vden and place-sum arms. CPU only. Results
are in reports/.../<arm>/errsplit-parts/. Rim / interior, as a share of the edges' error, and their PSNR:

| scene | edges' error share | rim share | interior share | vden rim / interior | place-sum rim / interior |
|---|---|---|---|---|---|
| lego | .891 | .358 | **.643** | 25.53 / 25.66 | 24.12 / 25.02 |
| ficus | .903 | .965 | .035 | 22.01 / 22.60 | 21.22 / 21.72 |
| drums | .857 | .575 | .425 | 19.67 / 17.61 | 19.11 / 17.30 |

- Lego's edge error is mostly interior detail (.64), unlike the ball (.12). Ficus's is almost all rim: leaves
  against the background. Drums is in between, and its interior is its worst part (17.6 dB).
- Per-vertex density lifted the rim more than the interior on lego (+1.41 against +0.64). That fits the ball:
  coupled density fixes geometry, and the interior is left to colour.
- **The projection.** Apply the ball's per-part gains to each scene's vden error shares (rim +0.31, interior
  +1.44, inside +1.81 on test; held-out's gains in brackets):

  | scene | edges | overall test | lands at | bar |
  |---|---|---|---|---|
  | lego | +1.00 (+1.07) | **+1.08 (+1.17)** | 33.95 | 34.70 |
  | ficus | +0.35 (+0.36) | +0.47 (+0.51) | 30.29 | 32.23 |
  | drums | +0.75 (+0.80) | +0.89 (+0.97) | 26.34 | 25.78 |

  It assumes the ball's per-part gains carry over, which is the same leap the ball made for vden. On lego that leap
  came out at the low end: the ball promised +2.3 test and lego delivered +1.1.
- **Book's rule (interior share ≥ about 0.5 on lego) is met.** Next: per-vertex colour in the card trainer, a
  calib_vertex-style measurement (correctness, s/it, memory at 6M), then a lego arm on refine-js-logd-vden.

## The rim: what addresses silhouette geometry with fixed vertices (2026-11-26, desk work)

Book's ask: the remaining error after lever 1 sits at the rim (lego .36, drums .58, ficus .96 of the edges). Have a
candidate ready.

Ruled out:
- moving vertices (move5: −1.3 at 10k, 3–6× slower; shelved);
- error placement (place-sum: +0.06 to +0.14);
- the random background (−1.22 on the old ball);
- more tets (lego's 5.04M against 6M under vden).

What is known about the rim:
- Per-vertex density helped it (lego +1.41, ficus +0.79, drums +0.56). Coupling the geometry works.
- What per-vertex log density cannot do is curve a boundary or thin a sheet inside a tet. (Corrected 2026-11-26:
  this line first said its opacity "ramps over the tet's whole width". It doesn't. A steep l, say −30 to +10 across
  a tet, puts the rise in a sliver where tau reaches 1, so a sharp boundary can sit anywhere in a tet.) Its log is
  linear in a tet, so its iso-surfaces are planes per tet, C0 across faces. It can't peak inside a tet, so it can't
  hold a sheet thinner than the tet, such as a ficus leaf.
- Per-corner density had sub-tet boundaries without the coupling, and overfitted.

Candidates, ranked by evidence:
1. **(Replaced; see the note after this list.) A per-vertex signed field with a VolSDF-style density.** f per vertex, linear inside a tet, and sigma =
   alpha · Psi_beta(−f), the Laplace CDF.
   - This gives a planar boundary at f = 0 anywhere inside a tet, sharp at scale beta, and continuous across faces.
     It is the coupling that worked, plus the sub-tet boundary that coupling alone couldn't give.
   - A segment's optical depth has a closed form: the Laplace CDF of a linear function integrates piecewise to
     exponentials.
   - Ball screen: a lindens layout "sdf" (about a day), 3 seeds against vden, judged on the rim.
   - It changes the density layout again, so it needs a ruling like decisions 21–23.
   - Risk: an SDF wants a closed surface. Ficus's semi-transparent foliage is not one. A per-vertex alpha, or an
     added log-density residual, may be needed there.
2. **A distortion loss** (BAR.md lever 3, never run). Mip-NeRF 360's loss pulls each ray's weight into one short
   interval, so a grazing ray's opacity concentrates at the surface.
   - No format change. A second loss term in the trainer and its backward. About a day with its check.
   - Ball screen against vden, judged on the rim. Cheap, but its mechanism sharpens along rays, and the rim's blur
     is across rays.
3. **Silhouette-consistent placement.** Re-meshes insert vertices on the surface of a finer visual hull (256³ or
   512³ against 128³). Faces then align with the silhouettes the train masks define, and the masks are already
   used.
   - No format change, hqref only (placement.py).
   - Ball screen: base runs with hull placement at re-mesh. Its limit is the visual hull: concavities and ficus's
     leaf rims fall outside it (the ficus checks).

**Candidate 1 replaced by quadratic (P2) per-node log density (Book, 2026-11-26).**
- Under its surface, the Laplace-CDF field is sigma = (alpha / 2) exp(−f / beta), which is per-vertex log density
  with a cap at alpha. Linear f has vden's planar iso-surfaces, so candidate 1 would re-measure vden.
- P2 stores log density at each tet's 10 nodes: its 4 vertices and 6 edge midpoints, shared across tets. The field
  is continuous and quadratic inside a tet. Its iso-surfaces curve, and it can peak inside a tet, which holds a
  sheet thinner than the tet.
- Along a segment, l is quadratic in arc length. tau is the integral of exp(quadratic), which has a closed form
  through erf (or Dawson's function when the curvature is positive).
- The ball screen is against vden on b60, with rim and interior reported separately, plus how many tets learn an
  interior peak or a strongly curved iso-surface.
- The same +0.5 rim bar applies before any trainer work. A ruling (a tet mesh with edge nodes) is needed only if
  it clears the ball.

Order: 2 and 3 can be screened without a ruling. 1 is the strongest mechanism and needs one. If lever 1's lego arm
lands near its projection, the rim decides the bar on all three scenes.

### Rim candidate 2, the distortion loss, on the edge ball (2026-11-26)

lindens' distortion term (67a3d64) ran over per-vertex density with per-tet colour, at weights 0.1 and 1.0, on the
three b60 base meshes. eval ran it on the node CPU. The control is the same layout without the term
(ball-vcolor/vc-tet). The rows are in reports/.../ball-distortion/. Change against the control, mean ± s.e. over 3
seeds, dB:

| weight | part | overall | edges | rim | interior | inside |
|---|---|---|---|---|---|---|
| 0.1 | test | +0.23 ± 0.01 | +0.21 | **+0.20 ± 0.01** | +0.26 | −0.02 |
| 0.1 | held-out | +0.14 ± 0.03 | +0.17 | **+0.19 ± 0.03** | −0.08 | +0.06 |
| 0.1 | train | −0.17 ± 0.02 | −0.17 | −0.15 | −0.38 | −0.23 |
| 1.0 | test | −1.14 ± 0.04 | −1.09 | −0.81 | −2.81 | −0.89 |
| 1.0 | held-out | −0.70 ± 0.11 | −0.68 | −0.45 | −2.70 | +0.26 |

- **At 0.1, a small, consistent gain that comes from generalisation.** Every seed gains on test (+0.22 to +0.25)
  and held-out (+0.09 to +0.18), and train falls 0.17. The rim gains +0.20 on test and +0.19 on held-out, which is
  what the term was for. The interior is flat.
- **At 1.0 it over-regularises.** Everything falls, the interior most (−2.8). Concentrating each ray's weight
  flattens the colour and shading edges inside the object.
- **The term's size.** Its pixel mean falls about 3.2× in each run, from about 0.024 to 0.0075 at weight 0.1. At
  the end it is about 4% of the loss.
- **Against the need.** The rim is 96% of ficus's edge error, which is 2.41 dB short. The ball's +0.2 on the rim
  would be about +0.2 on ficus. It's real but small. It doesn't reach the +0.5 a lever needs on the ball before it
  earns card code: the trainer would need the term through its per-hit scan, about a day.
- **Not yet ruled out at its best weight.** The optimum may lie between 0.1 and 1.0, or under 0.1. Bracketing it at
  0.03 and 0.3 is another six CPU fits on the node, about an hour. If no weight reaches about +0.5 on the rim, the
  distortion loss is parked, and the rim goes to candidate 1 (the per-vertex signed field, which needs a ruling) or
  candidate 3 (silhouette-consistent placement).

## The bake: what a candidate that bakes keeps (2026-11-26; D2 and D5)

bake.py (cafd352) baked each vden 40k model to per-tet density, by the volume mean of exp(l) or by sigma at the
centroid. Then a 5k per-tet refit ran from the volume bake: the vden recipe's final rates held constant, no
refinement, on the same mesh. Results are in reports/.../bake-<scene>/. Test PSNR / SSIM / held-out / LPIPS (vgg):

| scene | vden 40k | volume bake | centroid bake | refit 1k | refit 2.5k | refit 5k |
|---|---|---|---|---|---|---|
| lego | 32.878 / .9767 / 33.226 / .0263 | 31.397 / .9704 / 31.429 / .0383 | 31.881 / .9716 / 32.158 / .0380 | 32.095 | 32.320 | 32.421 / .9752 / 32.632 / .0306 |
| ficus | 29.821 / .9761 / 30.130 / .0286 | 29.639 / .9750 / 29.869 / .0315 | 29.772 / .9762 / 29.669 / .0307 | 29.716 | 29.650 | 29.563 / .9750 / 29.941 / .0310 |
| drums | 25.450 / .9436 / 26.087 / .0569 | 25.113 / .9396 / 25.622 / .0656 | 25.271 / .9403 / 25.903 / .0654 | 25.276 | 25.341 | 25.361 / .9424 / 25.961 / .0608 |

Change against vden on test (held-out), and the share of vden's gain over place-sum that remains:

| scene | volume bake | centroid bake | refit 5k |
|---|---|---|---|
| lego | −1.48 (−1.80), −26% | −1.00 (−1.07), 15% | −0.46 (−0.59), 61% |
| ficus | −0.18 (−0.26), 79% | −0.05 (−0.46), 94% | −0.26 (−0.19), 70% |
| drums | −0.34 (−0.46), 31% | −0.18 (−0.18), 63% | −0.09 (−0.13), 82% |

- **Lego loses the most, because its vden gain is sub-tet geometry.** Its volume bake lands under place-sum
  (31.40 against 31.70). The bake fills each boundary tet with its mean density and fattens the edges (24.42 dB
  against vden's 25.62). A 5k refit takes back about two thirds of the loss, and it is still rising at 5k.
- **Ficus and drums lose little.** Their gain over place-sum was spread over many tets rather than sub-tet. The
  ficus refit drifts down on test (29.72 to 29.56 from 1k to 5k) while held-out holds, ficus's camera-coverage
  pattern again.
- **The centroid bake beats the volume bake on test in every scene** (+0.48, +0.13, +0.16). It doesn't on ficus's
  held-out views (−0.20). In a tet that straddles a boundary, the volume mean counts the dense corner fully, so the
  tet goes opaque. The centroid's sigma is the geometric-mean side of it.
- **Cost.** A 5k per-tet refit is 0.14 to 0.16 s/it, 725 to 819 s of wall, and 4.2 to 4.8 GiB allocated. That is
  well inside the prepare check's budget for a scene.
- **Against the 5% margin.** Every bake and every refit passes on every scene. The worst is lego's volume bake,
  31.40 against a margin of 31.23 (0.95 × 32.878), and SSIM is far inside. So within the margin, a Part 2
  candidate may bake to per-tet density and keep anywhere from none to nearly all of vden's gain, depending on the
  scene and the bake. This is the evidence D5 asked for. Whether the margin stays as it is, is the user's call
  (Book takes it).
- **D2 (start2 native).** Already ruled native. The numbers support it: a baked start would hand Part 2 a model up
  to 1.5 dB under the reference on lego.

### The distortion bracket: parked (2026-11-26)

Weights 0.03 and 0.3 on the same meshes and seeds, eval on the node CPU. Change against the control, mean over 3
seeds, overall / rim / interior:

| weight | test | held-out |
|---|---|---|
| 0.03 | +0.20 / +0.15 / +0.22 | +0.06 / +0.08 / −0.04 |
| 0.1 | +0.23 / +0.20 / +0.26 | +0.14 / +0.19 / −0.08 |
| 0.3 | +0.17 / +0.18 / +0.12 | +0.18 / +0.24 / −0.20 |
| 1.0 | −1.14 / −0.81 / −2.81 | −0.70 / −0.45 / −2.70 |

- Every seed is positive from 0.03 to 0.3. Test peaks at 0.1. On held-out the rim keeps rising to 0.3 (+0.24) while
  the interior falls with the weight.
- The best rim gain is +0.20 on test and +0.24 on held-out, under the +0.5 bar. **The distortion loss is parked.**
  It can come back as a small add-on to whatever rim lever wins, at about 0.1. It costs a day of trainer support.
- The rim goes to P2 (screen running).

### Rim candidate 1, P2, on the edge ball: fails (2026-11-26)

lindens' P2 layout (410eed1), with per-tet colour, from scratch on the three b60 meshes. eval ran it on the node
CPU, at about 885 s a fit (1.7× the control). The control is vden, ball-vcolor/vc-tet. The rows are in
reports/.../ball-p2/. Change against the control, mean ± s.e. over 3 seeds:

| part | overall | edges | rim | interior | inside |
|---|---|---|---|---|---|
| test | −1.63 ± 0.29 | −1.47 | **−1.34 ± 0.43** | −2.34 | −3.07 |
| held-out | −0.70 ± 0.17 | −0.65 | −0.60 | −1.20 | −2.22 |
| train | +0.06 ± 0.34 | +0.09 | +0.17 ± 0.40 | −0.66 | −0.52 |

- **The mechanism is used everywhere.** Of the active tets, 100% are strongly curved and 96% have an interior peak.
  The median edge-node departure from the linear field is 9.6 in log units (seed 0; seeds 1 and 2 match).
- **It buys nothing on the views it fits.** Train is flat overall and on the rim (+0.17 ± 0.40), and it falls inside.
  So P2's extra freedom doesn't represent the ball's silhouettes better. It spends that freedom on peaks.
- **It generalises worse.** Test loses 1.6 and the inside 3.1. The outside class rises from 0.8% to 12% of test error
  (35.5 dB against 49.5), with none on held-out. Peaked density off the surface shows only from the test cameras.
  This is per-corner density's failure again: a sub-tet degree of freedom without the regularisation to match.
- **Verdict: P2 fails.** It is far from the +0.5 rim bar and negative on every part of test. A curvature penalty on
  the edge departures would at best pull it back towards vden: train shows no rim gain to keep. So I don't propose
  one. The ruling question doesn't arise.
- **Where the rim stands.** Every rim lever has now failed or come up short on the ball at fixed vertices:
  - error placement: +0.06 to +0.14 on the real scenes;
  - distortion: +0.20;
  - P2: −1.34.
  vden itself gave the rim +0.56 to +1.41 on the real scenes. That is still the only lever that moved it.
  Candidate 3, silhouette-consistent placement, is the last one listed. Its evidence on ficus, the rim scene, is
  against it: placement was flat there, and the leaf rims fall outside the hull.

### Moving vertices under vden on the edge ball (2026-11-26)

lindens' moving-vertex path (84ab6f8): vden with per-tet colour, from scratch on the three b60 meshes (9,512 vertices,
60,298 tets), 6000 iterations as the control. The vertices are a leaf with their own Adam at move_lr × mean edge,
decaying as the rest. The 8 corners are fixed and the connectivity never changes (no Delaunay rebuild). After each
step, move_guard reverts the vertices of any tet under 10% of its starting volume (up to 3 passes). eval ran both
rates on the node CPU, 1196–1217 s a fit. The control's 767–806 s were on the Mac, so the cost ratio isn't measured.
The control is vden, ball-vcolor/vc-tet, on the same meshes. The rows are in reports/.../ball-move/. Change against
the control, mean ± s.e. over 3 seeds (dB):

| move_lr | part | overall | edges | rim | interior | inside |
|---|---|---|---|---|---|---|
| 0.001 | test | +0.47 ± 0.19 | +0.46 | **+0.52 ± 0.23** | −0.02 | +0.27 |
| 0.001 | held-out | +0.06 ± 0.11 | +0.10 | **+0.08 ± 0.16** | +0.29 | +0.21 |
| 0.001 | train | +1.18 ± 0.17 | +1.18 | **+1.27 ± 0.20** | +0.39 | +0.62 |
| 0.003 | test | +0.40 ± 0.23 | +0.39 | +0.47 ± 0.27 | −0.20 | +0.23 |
| 0.003 | held-out | −0.00 ± 0.14 | +0.04 | +0.02 ± 0.19 | +0.28 | −0.21 |
| 0.003 | train | +1.42 ± 0.23 | +1.42 | +1.53 ± 0.28 | +0.52 | +0.53 |

By seed, test at 0.001 is +0.20, +0.84 and +0.37, and held-out +0.19, +0.16 and −0.16. The test outside class takes
1.3% of test error at 0.001 and 1.5% at 0.003, against 0.8% for the control. Held-out shows none.

- **The first rim lever that moves the train rim.** Train rim is +1.27 at 0.001 and +1.53 at 0.003. Every earlier
  lever left it flat at fixed vertices: P2 +0.17 ± 0.40, per-vertex colour +0.01. So the ball's silhouette error is
  partly representational, and vertex positions are the freedom that reaches it.
- **Most of that gain is fitting the views it trains on.** Train gains +1.2 to +1.4, test +0.4 to +0.5 and held-out
  about 0. This is the opposite of per-vertex colour's signature (train +0.08, held-out and test +0.43), which
  generalised.
- **Test and held-out disagree.** Both sit on the same three rings (16 test views at other azimuths, 6 held-out
  train views). Held-out has 6 views against 16, so it is the noisier one. (Corrected 2026-11-27: held-out is
  further from the fitted cameras by construction. It is 18.5° from the nearest one against test's median 10.1°;
  see item 5's camera gap below.) Even so, held-out rim is +0.08 ± 0.16 at 0.001, well under the +0.5 rim bar, and test rim
  (+0.52 ± 0.23) only touches the bar with the error spanning zero to +1. So this doesn't clear the bar.
- **More motion is more fitting.** 0.003 moves the vertices further (median 0.18 mean edges against 0.11; p99 0.80
  against 0.37). It adds +0.24 on train, −0.07 on test and −0.07 on held-out, and the test interior falls (−0.20).
- **The guard does most of the steering.** At 0.001 it reverts about 1,050 vertices a step (11% of them) and takes
  2.5 passes on average. At 0.003 it reverts about 2,480 a step (26%) and hits the 3-pass cap almost every step,
  so tets end under the 10% floor (min volume ratio 0.05 to 0.09). Without re-triangulation the silhouette motion
  squeezes tets, and the volume floor is what stops it. A revert also leaves the Adam moments pushing the same way
  next step. The effective motion is the gradient minus whatever the floor refuses.
- **What the ball can't say.** The ball fits 30 views; lego's holdout arms fit 90. A motion that overfits 30 views
  may overfit 90 less. The real campaign's moving path (moving.py, MOVING.md) re-triangulates between steps, and
  stalled on stability with per-tet density, not on quality. This screen tests motion at fixed connectivity only.
- **Verdict: not adopted as is.** It is the right kind of lever for the rim on the views it fits, and it doesn't
  carry to unseen views on the ball. 0.001 is the better rate of the two.

**What decides the next step: the rimcheck.** The queued errsplit on vden's fitted and held-out train renders
(lego, ficus, drums) says whether the real scenes' rim is representational. If the fitted rim sits well below the
inside, the real scenes have what the ball has, and motion has something to fit. Then the question is
generalisation, and the next ball screen would be one of these (proposed, not run):
- a displacement penalty ‖x − x₀‖² or a Laplacian on the displacement, to keep the train gain smooth across views;
- motion only within EDGE_RADIUS of the silhouette, so the inside keeps its vertices;
- motion together with per-vertex colour, whose gain does generalise.

If the fitted rim is already good on the real scenes, their rim gap is generalisation, and motion is the wrong
lever. Then this stops here.

**Book's ruling (2026-11-26): moving vertices is parked.** Don't port it and don't run it on a card. Held-out barely
moves, and the test gain is too small for the rim lever's bar. The three follow-ups above stay proposals only.
Book also cited the cost (about 2×). The fits ran on the node CPU (about 1,200 s) and the control on the Mac (about
790 s), so the ratio isn't a like-for-like measurement. The parking doesn't rest on it. The rimcheck still reports;
it now informs the bar question, not motion.

## Lever 1's colour term: the cheap forms on the edge ball (2026-11-26)

On the card, per-vertex colour's exact term (vdensity.segment_b, through e1s) cost about 12× vden's step
(calib_vcolour r1). lindens (18bd1fc) therefore screened two cheap forms of B in T [c_in (A − B) + c_out B]:
- "const": the B of a constant density at the segment's depth X, which is tetref's own linear_segment (the
  corner-colour layout's B over per-tet density);
- "mid": B = A / 2, so the two ends weigh the same.

Each ran per-vertex colour over vden on the three b60 meshes, 6000 iterations from scratch, on the node CPU. The rows
are in reports/.../ball-vcolor-cheap/. The paired change is mean ± s.e. over 3 seeds, in dB:

| term | against | part | overall | edges | rim | interior | inside |
|---|---|---|---|---|---|---|---|
| const | exact | test | −0.006 ± 0.007 | −0.007 | −0.010 | +0.063 | +0.067 |
| const | exact | held-out | **+0.045 ± 0.007** | +0.053 | +0.040 | +0.220 | −0.143 |
| const | exact | train | +0.024 ± 0.008 | +0.023 | +0.023 | +0.057 | −0.017 |
| mid | exact | test | −0.012 ± 0.007 | −0.010 | −0.013 | +0.017 | +0.000 |
| mid | exact | held-out | +0.020 ± 0.014 | +0.027 | +0.020 | +0.103 | −0.053 |
| const | vc-tet (vden) | test | +0.43 ± 0.11 | +0.43 | +0.30 | +1.51 | +1.88 |
| const | vc-tet (vden) | held-out | +0.47 ± 0.09 | +0.46 | +0.36 | +1.77 | +2.05 |

- **Both cheap forms keep the whole gain.** Against exact, both are within ±0.07 dB overall on every part.
  Against vden, const keeps lever 1's full signature: test +0.43, held-out +0.47, stripes +1.5 and insides +1.9.
- **const, as Book ruled.** It edges mid on held-out (+0.045 ± 0.007 against +0.020 ± 0.014) and on test (−0.006
  against −0.012). Its B is tetref's linear_segment, already in reference/, so the port needs no new colour maths.
  e1s, the continued fraction and the small-slope moments stay in hqref. mid is shorter arithmetic (B / A = 1/2),
  but it has no edge in quality.
- **Cost: this screen doesn't measure it.** The cheap fits took 641–759 s on the node CPU (2 threads), and exact's
  1874–1898 s were on the Mac. The 2.6× compares two machines. The card's cost is calib_vcolour's to measure,
  against vden's step (vdensity_ms_ratio and the step's seconds).
- **What the model now means.** A model fitted under a term is that term's model. fit.py's recipe carries
  colour_term, the snapshot's recipe keeps it, and score.py renders under it (vdensity.colour_term). If const is
  adopted, the freeze's per-vertex colour is tetref's linear-colour B over vden's τ, and the meta needs no new
  term key: there is one formula.

**The port (this commit).** colour_term ("exact", "const", "mid") runs through:
- vdensity.render and segment_colour_b;
- trainer.render_vertex: VertexComposite, _effective_colour (mid as ratio ½) and the per-band autograd backward;
- fit.py's recipe, check() and cross-check: a cheap term needs density_layout vertex and color vertex, and the
  refinement probe's per-tet colours render with no term;
- score.py.

calib_vcolour (format 2) now runs every per-vertex-colour check once per --colour-terms (default exact,const): the
forward against vdensity.render under the same term, the constant check, float64 gradients in each prefix mode,
and the step's speed and memory against vden's. The vden_passed control runs once. Calib r2 on this commit covers
both exact and const in one run.

**If the calib passes, the arm (for Book before eval queues it):** refine-js-logd-vden with color vertex and
colour_term const, at 40k, with the budget from the card's cap, on drums first and then lego. Its fit_seconds,
expect_tets and scoring factor come from the calib's step ratio and vdensity_ms_ratio.

## Refit on the final mesh: closed (Book, 2026-11-26)

The test: sanity-vertex (per-vertex density, 40k iterations, no refinement) from each scene's final vden mesh,
against the vden fit that grew that mesh.

| scene | card, seed | refit test | vden test | test | held-out | train | at 10k |
|---|---|---|---|---|---|---|---|
| drums | campaign GPU, 0 (vden's) | 25.124 | 25.450 | −0.33 | −0.29 | −0.25 | −0.40 |
| lego | second GPU, 1 (vden: campaign GPU, 0) | 33.029 | 32.878 | +0.15 | +0.07 | +0.31 | +0.13 |

- **Drums is the clean pair:** same card, seed and mesh (5,567,238 tets). The refit trails at every snapshot.
- **The loss is spread.** By errsplit on the 200 test views, edges fall 18.91 to 18.58 and insides 22.73 to 22.38.
  Outside falls 54.1 to 44.1, but it is under 1% of the error.
- **Lego's +0.15 is not evidence.** It changes card and seed together, and run-to-run spread at lego's scale is
  unmeasured. Held-out is only +0.07.
- **Book's ruling:** refit-on-final-mesh is closed as a freeze candidate. The earlier +0.19 on lego (sanity-tet
  against logd) doesn't repeat under vden.

Rows: reports/tet-campaign/hqref/sanity-vertex-drums/ and sanity-vertex-lego-3080-s1/.

## Calib r2 and the vcol arms (2026-11-26)

Calib r2 is calib_vcolour (format 2) on 1935229, on the campaign GPU, run on vden's fitted drums (5,567,238 tets) and
lego (5,038,270) models. Overall "passed" is false on both.

**Forward and speed** (drums / lego):

| term | psnr_min | vdensity_ms_ratio | s/it | over vden's step |
|---|---|---|---|---|
| exact | 117.7 / 121.8 | 6.68 / 6.77 | 5.02 / 4.73 | 12.4× / 12.6× |
| const | 115.9 / 120.4 | 1.25 / 1.26 | 0.917 / 0.862 | 2.27× / 2.30× |
| vden | | | 0.404 / 0.375 | |

**Gradients** (float / kahan / double): exact fails float and kahan on both scenes, and fails double on drums. const
fails float and kahan and passes double on both. vden's own control, with per-tet colour on the same model, fails
float and kahan and passes double on both.

**Book's ruling: const passes for the vcol arm.** vden fails the same two modes on the same models, so the failures
belong to the check on fitted 5M-tet models, not to the colour path. Under float, const's vertex rel_l2 (9e-4 to
3.6e-3) is no worse than vden's (1.5e-3 to 3.2e-2).

**Three readings, at Book's request:**
- **(a) exact's double fail on drums is a criterion edge.** The rule passes a mode if rel_l2 and bad_fraction are
  within the absolute bars (1e-3 each), or no worse than the float32 autograd control's. On view 0, rel_l2 is
  2.08e-4 against the control's 2.11e-4, and the vertex bad_fraction is 0.0031767 against 0.0031720: four of the
  851,834 vertices. vertex_sh is likewise a hair over, 0.00155 against 0.00152. Both are equal to the control
  within noise. A tolerance on the control's bad_fraction (say 5% over it) would pass this. I haven't changed the
  rule after the result; it is Book's call for the next calib.
- **(b) const's lower peak allocated is real, not an ordering effect.** speed() resets the peak stats and empties
  the cache before each measurement. The difference is in the parameters. vden trains per-tet SH,
  [T, 4, 3] = 255 MiB each for the parameter, its gradient and Adam's two moments, about 1 GiB in all. Per-vertex
  colour's [V, 4, 3] is 39 MiB each. That saving outweighs const's per-band autograd graph, so allocated comes out
  220 / 86 MiB under vden's. Reserved is 320 MiB over, from the graph's block churn. bytes_per_band_hit assumed
  equal parameter sizes, so it isn't meaningful here.
- **(c) vden trains at that float error.** trainer.PREFIX defaults to float, so vden's fits trained with vertex
  gradients at rel_l2 1e-3 to 3e-2 of float64 on these models. Per view the error is heavy-tailed (drums view 0
  3.2e-2, view 1 4.1e-3). calib_vertex's float check passed at 2–3e-4 on the earlier 6M meshes inherited from
  logd. Between that check and HEAD, the per-tet-colour path through VertexComposite changed only in arguments, so
  the larger error belongs to the vden-grown models. kahan is consistently worse than float, which a compensated
  sum shouldn't be. Neither blocks the arm, since vden reached its scores under float. Whether double's prefix
  would train better is untested.

**The arms (study.py):**
- **refine-js-logd-vcol**: refine-js-logd-vden with color vertex and colour_term const. Nothing else differs.
  - budget_from_limit: 7600 MiB under the campaign GPU's 8000 guard, and 8600 under the second GPU's 9000.
  - fit_seconds 53000: vden-drums' 15,556 s loop at 2.27 is about 35.3k s, and 53000 is 1.5× that. The planned
    span is 54,756 s. On the second GPU, eval can pass --fit-seconds for that card.
- **refine-js-logd-vcol-10k**: the same recipe with stop_at 10000.
  - fit.py's new stop_at ends the loop after that many iterations of the full 40k schedule: rates decayed for 40k
    and re-meshes at 1500 to 9000 as before. The 10k model is the full run's state there.
  - fit_seconds 11000: vden-drums' 10k loop of 3221 s at 2.27 is about 7.3k s, and 11000 is 1.5× that.
  - planned_seconds counts only the 10k snapshot: 11,939 s (3.32 h). Expected about 2.2 h: fit wall about 7.8k s,
    plus scoring about 110 s (vden's 89 at 1.25×; limit 272) and LPIPS about 60 s.
- **Scoring needs no new factor.** COLOR_FACTOR's vertex 1.5 covers const's 1.25 to 1.26.
- **One caveat for the 10k comparison.** The campaign GPU budget is now 7600, where vden-drums ran at 8200, and const
  reserves about 320 MiB more. So the vcol mesh may stop growing below vden's 5.57M tets. Compare at the tets
  each reached.

**A finding from the tests: re-meshes aren't bit-reproducible run to run on the CPU ball.** Two identical refining
fits give different meshes. Without refinement they agree to float32's last place. That is one source of the
unmeasured run-to-run spread. stop_at's test checks the refining case by its stages, and the fixed-mesh case
model for model.

## The rimcheck: where vden's train-view error is (2026-11-26)

The data: errsplit (edge_parts) on vden's fitted and held-out train renders at 40k, from score.py's 25 fitted train
views and the 10 held-out ones, beside the 200-view test split. Rows are in
reports/tet-campaign/hqref/rimcheck-{lego,ficus,drums}/.

PSNR by class (dB), fitted train / held-out / test:

| scene | edges | rim | interior edges | inside | outside |
|---|---|---|---|---|---|
| lego | 28.55 / 26.11 / 25.62 | 28.46 / 24.72 / 25.53 | 28.59 / 27.34 / 25.66 | 37.41 / 32.56 / 32.13 | 82.4 / 41.8 / 53.7 |
| ficus | 25.71 / 22.00 / 22.04 | 25.71 / 22.02 / 22.01 | 25.83 / 21.47 / 22.60 | 33.21 / 26.39 / 23.08 | 76.1 / 68.4 / 65.7 |
| drums | 22.35 / 19.44 / 18.91 | 23.08 / 20.33 / 19.67 | 21.10 / 18.10 / 17.61 | 24.45 / 23.77 / 22.73 | 70.1 / 58.5 / 54.1 |

Edges hold 76–97% of the error in every split. On ficus the rim is 95% of the edge pixels.

**My hand-off rule, applied as written (c90e632).** It said: "If the fitted rim sits well below the inside, the
real scenes have what the ball has, and motion has something to fit." On train, edges sit 8.9 dB below inside on
lego and 7.5 on ficus, but only 2.1 on drums, whose inside is weak as well. So by its own wording the rule fires on
lego and ficus. I wrote the rule too loosely, though, in two ways:
- **The gap isn't the rim's.** Rim and interior edges are within 0.15 dB at train on lego and ficus. On drums the
  interior edges are 2 dB worse than the rim. The ball's signature (a rim far below everything else) isn't on the
  real scenes.
- **"Below the inside" doesn't separate representation from pixels.** Any renderer at 400 px fits a high-frequency
  edge worse than a flat inside. The question is how far below a good fit we are.

**1. The train edge gap is representational on lego.** A class's MSE is at most the whole image's MSE over the
class's pixel share. So gsplat's train PSNR on lego (39.5, MEMO-capacity) bounds its train edges at
39.5 + 10 log10(0.221) ≥ 32.94 dB. vden's train edges are 28.55: at least 4.4 dB short, or about 3.9 after
pixel-centre scoring's 0.5 dB. A Gaussian model at the same resolution fits these edges far better, so at least 4 dB
of this is the representation (or its fit), not the pixels. On test the same bound gives gsplat's edges ≥ 29.04
against vden's 25.62.
- Overall on lego, vden trails gsplat by 2.5 dB on train (36.96 against 39.5). Its train-to-test gap is 4.08
  against gsplat's 3.8. So lego's shortfall is mostly fitting, with about 0.3 dB extra lost to generalisation.
- On ficus and drums, gsplat's train PSNR isn't measured, so the split is open there. The clean measurement is
  errsplit on gsplat's own train and test renders for the three scenes: render-only work, if eval still has the
  gsplat models.
- From train to test, vden loses 2.9 dB on lego's edges, 3.7 on ficus and 3.4 on drums. Gsplat's overall gap on
  lego (3.8) means losing about that much is normal. It isn't evidence that our edges generalise worse.

**2. The motion follow-ups.**
- **Motion confined to the silhouette band: dropped.** The error isn't rim-specific, and drums' worst edges are
  interior.
- **The displacement penalty and motion with per-vertex colour: still the only motion screens with a case.** On
  lego the edge gap is mostly fitting, which motion does do: the ball's train gain was +1.18. The ball's held-out
  barely moved (+0.06), but test gained +0.47 ± 0.19, so the ball doesn't say motion can't generalise. It says the
  gain is mostly on fitted views.
- **My recommendation: keep motion parked until the vcol arm reports.** Per-vertex colour raised the ball's edges
  and generalised, and it is now on the card. If vcol-drums at 40k still leaves lego-like train edges 3 dB or more
  under the gsplat bound, the one motion screen worth a ball run is motion with a Laplacian penalty on the
  displacement, on top of vcol. That folds follow-ups 1 and 3 into one, judged on held-out and test. Nothing on a
  card before it passes the ball.

**3. Ficus's inside overfits, but it is a small part of the error.** Inside falls 10.1 dB from train to test
(33.21 to 23.08), and held-out already loses 6.8. But inside is 2.2% of ficus's test pixels and 9.7% of its error:
removing all of it would gain at most 0.44 dB (lego 0.48, drums 0.67). Edges are 90%.
- **A cheap check of view dependence.** Score the vden ficus model with its SH linear terms scaled to 0 (degree 0)
  and to 0.5, on test, held-out and train, with errsplit. The model's SH is degree 1, so these are the only
  truncations. That is three score runs on the model as fitted, with no fit; it needs a small tool to write the
  scaled copy.
  - If test's inside rises at degree 0, view-dependent colour is memorising.
  - If edges fall, it is needed there.
- This is the same question as the sh1-penalty lever (MEMO-edges, "an sh1 penalty, for ficus"), asked without a fit.

**Two side findings.**
- **Lego's held-out views see haze.** Outside is 41.8 dB with 7.5% of held-out error, against 53.7 dB and 0.4% on
  test. outside_darker_share is 1.0, so the renders are darker than the white background: floaters visible from
  near-train cameras, not from test's orbit. It is small next to the edges.
- **Re-meshing isn't bit-reproducible** (stop_at's tests, d05c2ee). Two identical refining fits on the CPU ball give
  different meshes, so refinement is part of the run-to-run spread that the lego +0.15 refit fell inside.

**Correction: the gsplat train PSNR is unsourced (2026-11-26, later).** Eval found that the p1 bar runs record
test PSNR, SSIM and LPIPS but no train PSNR, and that they saved no models. The 39.5 came into MEMO-capacity from
a message of Book's on 2026-11-23, with no run behind it that can be traced. So the edge bound above (≥ 32.94 dB),
and the reading that lego's shortfall is mostly fitting, are provisional until gsplat's train PSNR is measured.
- The measurement: gsplat_renders on the nearest saved gsplat models. These are lego o2 and ficus o1 at step
  30000, all 100 train views, sh_degree 3. Their test PSNR is 0.25 to 0.28 under p1's, and their recipe differs
  from p1's in three fields: ssim padding, init colours and init quats.
- It gives gsplat's PSNR on our own 25 fitted views directly.
- No drums gsplat model is saved.

**The source, and a method error in the bound (2026-11-26, later still).**
- **Where 39.5 came from** (Book): eval rendered the o2 lego --visuals step-30000 model (the model Job A uses) on
  d4cefb0 on 2026-11-20, giving a train mean of 39.47 over all 100 train views and test 35.40. It was in eval's
  notes only. Three views hold it down: r_27 26.31, r_12 28.61 and r_66 28.90; every other view is ≥ 34.84. So it is
  o2's number, not p1's, and over 100 views, not our 25.
- **The bound mixed two kinds of PSNR.** A class's MSE is at most the whole image's MSE over its pixel share, but
  both have to be pooled over the same pixels. errsplit's class PSNRs are pooled; 39.47 is a mean of per-view PSNRs.
  A few bad views pull a pooled PSNR far below that mean.
- **Our 25 fitted views contain two of the outliers.** score.py takes the first 25 train views outside the holdout,
  r_0 to r_27, so r_12 and r_27 are in.
  - A rough estimate: the other 97 views at their mean (39.83), plus r_12 and r_27. That puts gsplat's pooled PSNR
    over our 25 at about 36.1.
  - Its train-edge bound would then be about 29.6 dB, only about 1 dB above vden's 28.55, not 4.4.
  - The estimate assumes the 23 other views are uniform, so it is only indicative.
- **So the rimcheck's point 1 is withdrawn until Job A reports.** "The train edge gap is representational on lego"
  and "lego's shortfall is mostly fitting" are not findings. Job A measures gsplat's error by class on exactly our
  views, pooled as ours is, and settles both.

## Ship r3, and the second GPU's memory margin (2026-11-26)

**The result.** refine-js-logd-vden on ship, on the second GPU under the 9000 MiB guard (192d5d4), completed. At 40k:
test 29.523, held-out 29.565, train 33.565, at 4,149,400 tets. Place-sum ship (4,134,949 tets) had test 28.912,
held-out 29.092, train 33.534.
- So test +0.61 and held-out +0.47 at about the same tet count, SSIM 0.8924 against 0.8876, and LPIPS (VGG)
  0.1028 against 0.1141. Train gains only +0.03.
- The bar is 30.58: 1.06 short.
- Test by snapshot: 29.042, 29.382, 29.478, 29.523 (10k to 40k). It rises at every snapshot, like drums.
- Where the gain is (errsplit, test):

  | class | pixels | place-sum | vden r3 | gain |
  |---|---|---|---|---|
  | outside | 52.4% | 31.54 | 35.37 | +3.83 |
  | edges | 15.4% | 22.56 | 22.96 | +0.39 |
  | inside | 32.2% | 28.26 | 28.42 | +0.17 |

- The error shares go from 21.6 / 50.2 / 28.2% to 10.9 / 56.0 / 33.1%. On ship, per-vertex density mainly removes
  floaters. Edges gain less than on the other three (+0.45 to +0.94), and edges and inside now hold 89% of the error.
  The rim and interior edge parts are about equal (22.77 and 23.13), as on lego.
- The fit was on a different card from place-sum's, so the fit time and render time aren't compared here.

**The margin.** The fit's NVML peak was 8948 MiB against the 9000 guard: 52 MiB to spare. The guard had planned a
floor of 168 (GUARD_MARGIN_MIB). The re-mesh budget was 8526 (9000 − 306 − 168), and the largest stage peak was
8274 reserved, at stage 6. 8274 + 306 = 8580, so 368 MiB reached NVML that the budget model doesn't account for.
- **The overhead didn't rise.** The guard's 94 overhead samples (NVML for our pid less torch's reserved pool, every
  500 iterations and at each stage start) never exceeded 306. So what was missing is torch reserved, or overhead
  between iterations, in some window the samples miss.
- **One window had no record: the re-mesh.** close_stage reads a stage's peak before the re-mesh, and
  fresh_stage_memory resets the peaks after it. So nothing recorded the re-mesh's own reserved peak. The study
  watch keeps one peak for the whole fit, with no time, so it can't show which window the 8948 came from.
- **The likely source is the last re-mesh's scoring** (stage 6, at 3.96M tets, starting with stage 5's pool of 8112
  reserved).
  - The probe render and its backward happen while the last step's SH gradients are still held (48 B a tet, 181
    MiB). The per-tet probe and its gradient add another 96 B a tet, and the previous view's probe was held through
    the next view's renders.
  - 8948 − 306 = 8642 reserved at the peak, 530 over stage 5's peak. That is the right size for this.
  - That is an inference, not a measurement. The other in-stage candidates (snapshots, cross-checks) fall inside
    a stage's reserved peak.
- **The earlier runs don't separate it.** Every campaign GPU arm before fresh_stage_memory shows NVML = largest stage
  peak + 232 exactly. But their peaks were cumulative (no reset), so a re-mesh peak would have been inside a
  stage's. Ship r1 and r2 were stopped in a stage after a completed re-mesh, so theirs was a stage overrun (the
  overhead that ProcessMemory now measures).

**The fix (fit.py, this commit).** The fix measures each window, lowers the re-mesh's peak, and budgets for the
peak that remains.
- **Measured.**
  - Each re-mesh row now has its own peak_reserved_mib and peak_allocated_mib.
  - With NVML, every stage row and re-mesh row also has nvml_peak_mib, from PeakWatch: an in-process NVML poll of
    our pid at the guard's 0.05 s, one window per row. The window is dropped at each cache release, so no window
    compares a pool held before a release with peaks after it.
  - A window's NVML peak minus its reserved peak can't exceed the overhead in that window, so it raises the
    overhead the budget uses (ProcessMemory.window). An overhead transient between samples is caught that way.
- **Lowered.**
  - The last step's gradients are set to None before a re-mesh. The next step sets them to None anyway, so nothing
    reads them.
  - The re-mesh starts from a released cache (fresh_stage_memory).
  - score() drops each view's probe, image and error before the next view.
  - None of this changes the numbers: the same tensors are computed, and only when they are freed changes.
- **Budgeted.** A stage that another re-mesh follows is capped at (guard − overhead − margin) / q, where q is the
  largest ratio seen of a re-mesh's peak reserved to its stage's peak, at least 1. The current re-mesh's scoring
  phase counts as soon as it is measured, before the plan, so the first re-mesh is covered too. The last stage has
  no re-mesh after it, so it keeps the full budget. The rows record remesh_ratio_used, remesh_follows and
  score_peak_reserved_mib.
  - This part does change results (Book, on 79fd61a). A stage that a re-mesh follows gets a smaller budget, so
    its tets, and possibly the final mesh's, can come out below an uncapped run's. A vcol-against-vden comparison
    on 79fd61a or later reports tets per stage next to vden's.
- **PeakWatch's cost.** It polls NVML every 0.05 s on a thread. Its s/it cost comes from the first run's profile
  rows against d05c2ee's. If it costs more than about 1%, the interval goes up.
- **Tests (CPU).**
  - guarded_budget and remesh_ratio, including r3's numbers.
  - The window overhead.
  - PeakWatch's windows and thread.
  - A guarded refining fit's rows. Off the card q is 1 and no peaks are read.
  - The card path itself (the peaks, the watch) runs only on the card. The first second GPU run is its test.

**The expected margin for vcol drums on the second GPU.**
- By construction, at least 168 MiB under the guard at every stage and re-mesh. That holds as long as the overhead
  doesn't first jump in the last stage (31k iterations with no re-mesh after it).
- r3's stage 6 came in 252 under its projection. So expect an NVML peak of about 8580 to 8830, a margin of about
  170 to 420 MiB.
- The vcol rows will show:
  - whether the re-mesh was the window (nvml_peak_mib and peak_reserved_mib per row);
  - its q (expected above vden's, since vcol has no per-tet colour in training but the probe is per tet).
- vcol's extra reserve only lowers the tets the budget allows. It doesn't lower the margin.

## vcol-10k on drums (2026-11-26, campaign GPU, d05c2ee)

**The result.** refine-js-logd-vcol-10k is vden's recipe with colour per vertex under the const term, stopped at
10k. On drums it is positive on every split except train. Against vden-drums at 10k, at 5,022,235 tets against
5,567,238:

| split | vden 10k | vcol 10k | change |
|---|---|---|---|
| test | 25.403 | 25.620 | +0.22 |
| held-out | 26.041 | 26.333 | +0.29 |
| train | 27.670 | 27.502 | −0.17 |
| LPIPS (VGG) | 0.0593 | 0.0485 | −18% |
| SSIM (test) | 0.9437 | 0.9483 | +0.0046 |

- At 10k vcol is already above vden-drums at 40k (test 25.450, held-out 26.087), with 10% fewer tets.
- It is 0.16 short of drums's 25.78 bar.
- Train falls while held-out and test rise. That is the generalising signature the ball showed: per-vertex colour
  shares colour across a vertex's tets, so it fits the train views less tightly and the others better.
- By class, test, against vden-drums's 40k errsplit:
  - edges 19.10 against 18.91, +0.19 (rim 19.85 against 19.67, interior 17.81 against 17.61);
  - inside 23.20 against 22.73, +0.47.
  - Edges are still 86.5% of the error.
- Cost: stage 6 ran at 0.774 s/it against vden's 0.412 at 5.57M (1.9×). The 10k loop was 7,084 s against vden's
  3,221. The reference scorer took 297 ms a frame.

**Why stage 0 reserved 6876 MiB against vden's 5872** (Book's question). It is not a transient. It is a steady
per-hit cost over a stage that has more than twice the hits of any later one.
- **Stage 0's hits are steady and the same in both arms.** Both start from the same 1,337,878-tet mesh at density
  0.05. The mean was 26.7M hits a render, and the max was 1.04 times the mean all through the stage. Re-mesh 1
  prunes the empty space: 52,954 points in vcol and 50,394 in vden. After it, stage 1's hits fall to 12.1M in vcol
  and 14.6M in vden. So no one moment drives stage 0's peak, such as the colour init or the first probe.
- **vcol costs more per hit and less per tet.**
  - At stage 0, vcol allocated 5488 MiB against vden's 4726 (+762) at identical meshes and hits.
  - vden holds per-tet SH: 48 B a tet for the parameters, 48 for the gradients and 96 for Adam, about 245 MiB at
    1.34M tets. vcol doesn't.
  - So vcol's per-hit work costs about 1 GiB more at 27.8M hits (hits_max), about 38 B a hit. That is the const
    term's entry and exit colours and their autograd.
  - On a fitted 5M-tet mesh (about 17.7M hits) the same arithmetic gives vcol about 250 MiB below vden. That agrees
    with calib r2's const-against-vden allocated (−220 and −86).
  - So the +1 GiB at stage 0 and calib's small difference are the same cost, at different hit counts.
- **Where it costs tets: the planner.** growth_plan takes a stage's peak to scale with its points: g = budget /
  peak = 7600 / 6876 = 1.105. Stage 0's peak, though, is mostly hits that the same re-mesh prunes. Stage 1 then
  peaked at 4116, 46% under the 7600 that growth was planned for.
  - Re-meshes 2 to 5 were growth-bound at 1.4, so the 1.105 was never made up.
  - Re-mesh 6 was budget-bound again (1.299), and the run ended at 5.02M.
  - vden's stage 0 peaked at 5872, which held its re-mesh 1 only to 1.396.
- **A fix (this commit, opt-in, not in any arm): refine "growth_credit".**
  - A re-mesh may make up what the budget held earlier ones under growth, still capped by budget over the measured
    peak.
  - The credit is growth^k over the product of the factors taken, between 1 and growth, so no step is more than
    growth² (1.96).
  - On drums vcol, re-mesh 2 could have taken 1.4 × 1.267 = 1.774, under 7600 / 4116 = 1.85.
  - It never trusts a projection the data hasn't measured, since each step stays under budget / measured peak.
  - It does change the schedule: one larger step after a held one.
  - Off by default, so every arm's recipe and results are as they were. Turning it on for the vcol 40k arms is
    Book's call. If it is on, the vcol-against-vden comparison changes in two ways at once (colour and schedule),
    and the tets per stage have to be shown with it.
- Reducing the per-hit cost itself (fewer saved per-hit tensors in the const path) is kernel and autograd work. It
  is not cheap before lego 40k.

## Jobs A and B: gsplat's error by class, and ficus's SH scaled (2026-11-26, campaign GPU, 64e8307)

**The models.** Job A rendered the saved gsplat models nearest to p1 with gsplat_renders: lego o2 and ficus o1,
both at step 30000, SH degree 3, 400 px. They are labelled substitutes. Their test PSNR is 35.40 and 32.97, 0.25
to 0.28 under p1's, and their recipe differs from p1's in three fields. Drums has no saved gsplat model. errsplit
then split both models' error by class on the same views, with the same masks.
- Train is our 25 fitted views, r_0 to r_27 without r_5, r_15 and r_25.
- **The held-out views are not comparable.** gsplat fitted all 100 train views, so its "held-out" rows are fitted
  views. They are kept only for view-by-view comparison.
- Class PSNRs are pooled over each class's pixels, the same for both models. The split PSNR is score.py's mean
  over views.

**Lego: both fitting and generalisation.**

| | gsplat train | vden train | gap | gsplat test | vden test | gap |
|---|---|---|---|---|---|---|
| split PSNR | 38.72 | 36.95 | −1.77 | 35.39 | 32.88 | −2.51 |
| edges | 29.73 | 28.55 | −1.18 | 27.56 | 25.62 | −1.94 |
| inside | 38.52 | 37.41 | −1.11 | 34.23 | 32.13 | −2.10 |

- Of the −2.51 on test, about 1.77 is already there on the fitted views. That part is fitting, which more capacity
  or motion can address. The other ~0.75 is generalisation.
- From train to test, gsplat's edges fall 2.17 dB and ours 2.93: 0.76 more. Inside falls 4.29 against 5.28: 0.99
  more. So both classes generalise about 0.75 to 1.0 dB worse than gsplat's.
- **The withdrawn bound, settled.** The train edge gap is −1.18 (gsplat 29.73), not the −4.4 the unsourced 39.5
  implied. The bound pointed the right way but was about 3.7× too large. The pooling-corrected estimate (≈29.6, a
  gap of about 1 dB) was close. "The train edge gap is representational" and "lego's shortfall is mostly fitting" are
  replaced by the split above: about 70% fitting and 30% generalisation on test.
- **r_12 and r_27 are hard for both models.** gsplat scores 28.61 and 26.31 on them, vden 28.12 and 25.47. They
  are the two lowest train views for both, so they are not a gsplat quirk.
- gsplat's error is 90% edges on test, the same as ours (89%).

**Ficus: the inside is the biggest gap in dB, but the edges are the bigger PSNR lever.**

| | gsplat train | vden train | gsplat test | vden test | test gap |
|---|---|---|---|---|---|
| split PSNR | 36.27 | 34.20 | 32.97 | 29.82 | −3.15 |
| edges (16% of pixels) | 27.74 | 25.71 | 24.97 | 22.04 | −2.93 |
| inside (2.2%) | 36.49 | 33.21 | 31.33 | 23.08 | −8.25 |

- Inside falls 10.1 dB from train to test in vden, against gsplat's 5.2. It is the largest single gap.
- But inside is 2.2% of the pixels and 9.7% of vden's test error. Even all of it removed is worth at most 0.44 dB
  of test PSNR. Edges carry 90%, and they are 2.93 dB behind gsplat: a train gap of 2.03 and a train-to-test drop
  0.90 worse (3.67 against 2.77).
- Note the SH degrees: gsplat runs degree 3 and we run 1, and gsplat's inside still generalises better. So the
  gap isn't too much view dependence in itself. It is view dependence fitted to the wrong thing.

**Job B: post-hoc SH truncation doesn't help.** This is the vden ficus model at 40k, its SH linear terms scaled by
s, scored on the same views.

| s | test | held-out | train | inside test | inside held-out | edges test |
|---|---|---|---|---|---|---|
| 0 (degree 0) | 28.41 | 28.81 | 30.70 | 20.53 | 22.82 | 20.89 |
| 0.5 | 29.50 | 29.85 | 32.91 | 22.22 | 25.27 | 21.81 |
| 1 (as fitted) | 29.82 | 30.13 | 34.20 | 23.08 | 26.39 | 22.04 |

- s = 1 is best on every split and class. Truncation loses most on train, but test and held-out lose too, and
  inside on test loses 2.55 dB at degree 0.
- So the inside's view-dependent colour carries real signal on unseen views. It isn't pure memorisation that a
  cheaper SH could cut.
- If there is a fix, it is in training: how the colour and the geometry are fitted together (a regulariser, a
  later SH start, or thin-leaf geometry). It isn't a smaller SH at render time.

**What is left for ficus's inside, ranked** (no card runs; each with a screen):
1. **Wait for vcol on ficus.** Per-vertex colour shares colour across a vertex's tets, which is the kind of
   constraint the inside lacks. On drums at 10k it gained +0.47 inside on test against vden's 40k.
   - Cost: none beyond a ficus vcol-10k (about 2.5 h on the campaign GPU), whose rimcheck and errsplit give the inside
     rows directly.
   - Screen: already passed on the ball (vcol generalised there).
2. **A desk check on existing renders: inside error against camera gap.** Use the test and held-out per-view
   errsplit rows at s = 0, 0.5 and 1, with camgap.py's distance to the nearest fitted camera.
   - If s < 1 wins on the far-gap views while losing on average, view dependence extrapolates badly, and items 3
     and 4 have a case.
   - If s = 1 wins at every gap, the colour is right and the fault is geometry (item 5).
   - Cost: under an hour, Mac only, no new runs.
3. **A later SH start.** sh1 is held at 0 until a set iteration (for example the end of refinement at 9k), so
   geometry and DC colour settle first, as 3DGS's degree schedule does.
   - Cost: a few lines in fit.py (sh1 masked in the optimizer), and a recipe key.
   - Screen: the CPU ball, held-out and test inside. Caveat: the ball must have view-dependent colour, or it can't
     show the trade-off. If it doesn't, the screen is the item 2 analysis plus a ball variant with a specular
     target, which is more work.
4. **An sh1 penalty** (an L2 on the linear terms, MEMO-edges's earlier sh1 lever). Same cost and screen as item 3.
   It is a softer form of the same idea. Item 3 first, because it adds no weight to tune.
5. **Thin-leaf geometry.** If items 2 to 4 point at geometry, leaves fitted too thick or fuzzy make the colour
   compensate per view. The parked motion screen (motion with a Laplacian displacement penalty on top of vcol) is
   the candidate.
   - Cost: the most; a ball screen first, as already planned.
6. **SH degree 2 or 3.** gsplat's degree 3 generalises better here, but on Gaussians. Ours would be a change to
   trusted spec and tetref, and MEMO-capacity's verdict is "not now".
   - Screen: none cheap.

For ficus's PSNR, though, the edges are the lever (90% of the error, 2.9 dB behind gsplat). The inside is worth at
most 0.44 dB.

## insidegap on ficus: view dependence against camera gap (2026-11-26, node CPU, 14ca25c)

**The check.** The ficus test and held-out views are split into thirds by their gap to the nearest fitted camera
(camgap's gap). Each third gets the pooled inside PSNR of the vden ficus model at 40k with its SH linear terms
scaled by s = 1, 0.5 and 0 (Job B's copies), and of gsplat o1. Inputs were the reports' errsplit rows. Eval ran
it as a CPU job on the node, and its rows are in reports/tet-campaign/hqref/insidegap-ficus/.

**Test** (67, 67 and 66 views; median gap 6.3°, 11.7° and 19.2°), pooled inside PSNR:

| set | near | mid | far | near to far |
|---|---|---|---|---|
| s1 (as fitted) | 27.25 | 22.72 | 21.29 | −5.96 |
| s0.5 | 25.78 | 21.87 | 20.58 | −5.20 |
| s0 (degree 0) | 22.95 | 20.26 | 19.23 | −3.72 |
| gsplat o1 | 33.89 | 31.61 | 29.61 | −4.28 |

- Against s1 by third, with the share of views where the set's inside beats s1's:
  - s0.5: −1.47 (0), −0.85 (0), −0.70 (0.06);
  - s0: −4.30, −2.46, −2.06, winning no view;
  - gsplat: +6.64, +8.90, +8.32, winning every view.
- Edges against s1: s0.5 −0.42, −0.33, +0.01; s0 −1.61, −1.29, −0.66; gsplat +2.91, +3.00, +2.90.
- The gap correlates with the per-view inside difference against s1 (Pearson / Spearman):
  - s0.5 0.58 / 0.54;
  - s0 0.60 / 0.61;
  - gsplat 0.07 / 0.06.
- Held-out (10 views, thirds of 4, 3 and 3): s0.5 −1.61, −0.87, −0.81; s0 −4.27, −3.32, −3.01, the same
  pattern.

**What it says.**
- **Truncation loses in every third, near and far.** By the reading rule set before the run, view dependence
  doesn't extrapolate badly: s = 1 wins on every third, and a truncated SH wins almost no single view. Items 3 and 4
  (a later SH start, an sh1 L2 penalty) are dropped (Book).
- **What SH buys shrinks with the gap**, from +4.30 dB near to +2.06 far (s1 against s0). It is worth most on views
  close to a fitted camera and less on far ones, but it is still positive at 19°. That is why s1 falls faster with
  gap (−5.96) than gsplat (−4.28), while s0's own fall (−3.72) is no steeper than gsplat's. The steeper fall is the
  decaying benefit of view dependence, not a second fault.
- **The main gap doesn't depend on the gap.** gsplat leads by 6.6 dB even in the near third, where cameras are
  within 9° of a fitted one, and by about 8.3 to 8.9 beyond. Its lead over s1 is uncorrelated with gap (0.07). So
  most of ficus's inside gap is not about generalising to unseen views. It is there at the views we fit around:
  representation, meaning thin leaves at our tet density, and how colour and geometry are fitted together.
- **Item 5 is the remaining candidate**: motion with a Laplacian displacement penalty on top of vcol, on the ball
  first. It comes after vcol ficus-10k reports, since per-vertex colour may move the inside by itself.
- **The weight.** Ficus's inside is worth at most 0.44 dB of test PSNR (2.2% of pixels, 9.7% of the error). The
  edges are the real lever: 90% of the error, and 2.9 dB behind gsplat, a gap that is the same in every third
  (+2.91, +3.00, +2.90). So the edge gap does not depend on camera gap either.


## The ficus vcol-10k NaN, and resuming a fit (2026-11-27, 36d1a89)

**What stopped it.** ficus vcol-10k (d05c2ee, campaign GPU) stopped at iteration 881, in stage 0, on a non-finite loss.
Three of the image's 480,000 values were non-finite, every param was finite, and 18k of the 200k vertex density
gradients were non-finite. The lead, from the code: per-vertex colour is the only path that divides by the plane
barycentrics' sum (trainer.unit_sum, and vdensity.render's c_in and c_out). On a sliver the float32 barycentrics
can sum to exactly 0: room's cancellation error is about 2e-7, near this mesh's 6.8e-7 smallest height. lam / 0 is
inf and NaN, so the hit's colour poisons all three channels of its pixel, and the SSIM window spreads the gradient.
vden's tet colour doesn't divide, which is why it ran clean on the same stage-0 mesh. vcol_nonfinite.py checks this
from the dump on the node CPU. The card confirmed it (below).

**The finding (vcol_nonfinite.py on the node CPU, 36d1a89; reports/tet-campaign/hqref/vcol-nonfinite-ficus/).**
The CPU did not reproduce the NaN: over 23.4M hits no sum is 0, none is more than 0.25 from 1 (26 are more than
0.01 off), no pixel is non-finite either way, and the guarded backward is finite. The smallest sum, 0.881, points
at the cause all the same:
- It is the mesh's thinnest tet (486291, smallest height 6.76e-7, 1e-4 of the median: the dump's height_min), at
  pixel [217, 196] of view 14. The 18,172 non-finite-gradient vertices centre at (217.3, 197.3), on that pixel.
- The ray crosses it in one float32 ulp of t (t_in 4.42, length 4.77e-7). The entry lies on one edge, the exit on
  the opposite one, and a barycentric swings by up to 0.71 over that ulp.
- So float32 rounding of room - t n.d moves each coordinate by a sizeable fraction of 1: the CPU's sum is already
  0.12 off. The card computes the hits in find_hits and the dot products in its own order, so its last bits differ
  from the CPU's, and a sum of exactly 0 there is a rounding of the same kind. That 0 / 0 is not reproduced;
  the evidence for it is the tet, the pixel and the scale.
- **rows_guarded is 0** on this view: on the real 1.34M mesh, the guard changes no row the CPU computes.
  On the card, it would change that one sliver row and any like it.
- The fixture test (UnitSumTest.test_ficus_vcol_10ks_sliver_hit) holds the real rows. The CPU's pass the guard bit
  for bit. The card's (an all-zero entry row and an exit row summing to 0, the CPU's moved one ulp step on; below)
  give 3 non-finite values unguarded and none guarded.
- The card-side confirmation is the same script with the CUDA hits (--device cuda, bc6a5e5). Its result follows.

**The card confirms it (vcol_nonfinite.py --device cuda on the campaign GPU, bc6a5e5, 2026-11-27 03:54, under a minute;
vcol_nonfinite-cuda.json).** Same dump and view, with the card's hits (find_hits) through trainer.render_vertex,
once with the plain weights and once with the guarded ones:
- **The plain weights reproduce the stop.** There is one non-finite colour hit: pixel [217, 196], tet 486291. Its
  3 image values are the run's 3. The guarded weights leave no non-finite colour, pixel or gradient
  (vertex_log_density 0 of 200,008; vertex_sh 0 of 2,400,096).
- **On the card that hit's entry row is all zeros** (sum exactly 0). Its exit row [-0.585, -0.296, 0.706, 0.175]
  also sums to 0 there (1.5e-8 in torch's CPU summation order). The CPU's row at that pixel, [0.585, 0.296, 0, 0],
  is the card's row at the next pixel, [218, 196]. Every coordinate in the card's four rows for this tet is a small whole multiple of its one-ulp swing
  (0.585, 0.296, 0.706, 0.175). float32 resolves the position across the sliver only to whole ulps of t, and
  the last bits of t decide which pixel gets the zero row.
- **The cause is confirmed:** a zero barycentric sum in the campaign GPU's float32 hits on the mesh's thinnest tet.
- **The guard takes 3 rows on the card, against 0 on the CPU.** All three are hits on tet 486291, with sums of 0,
  0.477 and 0.646. Every finite pixel is bit-identical either way (pixels_differing 0, image_diff_max_on_finite 0).
  The two non-zero rows' tau is 1.8e-6 and 7.7e-6.
- **The script's backward is of the image's sum.** The one NaN pixel reaches the 573 density gradients of the
  vertices along its own ray, and 48 SH values (the tet's 4 vertices × 12). The run's 18,172 came through SSIM's
  window, which spreads the pixel to its neighbours' rays.
- ficus vcol-10k r2, on 36d1a89, ran past iteration 881 to the end (01:50 to 03:54). Its write-up is separate.

**The fix (36d1a89, accepted).** vdensity.colour_weights is lam / sum(lam) bit for bit on any barycentric row. On
any other row (a value outside [-0.25, 1.25], a sum more than 0.25 from 1, or a non-finite quotient) it clamps the
row to [0, 1] and rescales. The tau path is unchanged. On a normal render the guard is bit-identical: images and
both gradients, float32 and float64, every colour term. The 09:10 lego and drums 40k runs and the ficus rerun go
on 36d1a89 (Book). nonfinite stays "stop" on all three.

**Item 5 needs the plain branch's denominator made safe.** The guard's forward is safe under torch.where, but its
plain branch lam / s has no safe denominator. Autograd would backpropagate 0 / s through the branch torch.where
dropped, which is NaN at s = 0. Today nothing breaks, because lam carries no gradient (in _vertex_colour_backward
only the vertex logs and corner colours require one). With vertex motion (item 5), lam carries one. Before item 5
runs, the plain branch becomes lam / torch.where(ok_s, s, 1), as the fallback's is, with a test that uses
lam.requires_grad on a zero-sum row (Book, 2026-11-27).
Done (2026-11-27): the plain branch divides by the sum only where it is within 0.25 of 1. The forward is bit for
bit 36d1a89's, and so are the barycentric rows' gradients; every row's gradient is finite
(UnitSumTest.test_the_guards_gradient_is_finite_on_a_zero_sum_row).

**Proposal: resume a fit from its last snapshot (for Book's decision; not built).** fit.py can't resume. A snapshot
holds the model and its mesh, and recipe "init" restarts from a model only with fresh Adam, no refine and tet colour.
A NaN late in a 14 h 40k run therefore costs the whole run.
- **What a snapshot would also save:** Adam's moments and step count; the RNG states (view order, jitter,
  background); the log so far (stages, re-mesh rows, snapshots); the re-mesh state (the guard's q and overhead, the
  memory windows, the growth history that growth_credit reads); and the LR schedule's position.
- **The resume path:** `fit.py --resume OUT` reloads all of that from the last snapshot and continues at its
  iteration, on the same code sha (it refuses another sha).
- **The test:** a CPU fit stopped at a snapshot and resumed is bit-identical to the same fit run straight through
  (params, Adam state, log), across a re-mesh and the colour switch.
- **Cost:** 4 to 6 hours of work, plus one CPU test fit. Snapshots grow by Adam's moments, about 2x the model.
- **When:** Book decides when a long run actually dies, or at the freeze.

## vcol-10k on ficus (2026-11-27, campaign GPU, 36d1a89, r2)

**The result.** refine-js-logd-vcol-10k on ficus, rerun on the guarded colour weights after the NaN stop. It ran
01:50 to 03:54 and passed iteration 881. Unlike drums, it is ahead of vden at 10k on every split, train included.
At 10k vcol has 5,961,263 tets and vden 5,974,630:

| split | vden 10k | vden 40k | vcol 10k | vs vden 10k | vs vden 40k |
|---|---|---|---|---|---|
| test | 29.906 | 29.821 | 30.194 | +0.29 | +0.37 |
| held-out | 29.910 | 30.130 | 30.058 | +0.15 | −0.07 |
| train | 32.790 | 34.204 | 32.997 | +0.21 | −1.21 |
| SSIM (test) | 0.9762 | 0.9761 | 0.9786 | +0.0024 | +0.0025 |
| LPIPS (VGG) | 0.0306 | 0.0286 | 0.0242 | −21% | −15% |

- On test, vcol at 10k is above vden at 40k. vden-ficus falls on test from 10k to 40k while train rises, so
  whether vcol keeps its lead to 40k is not known from this run.
- It is 2.04 short of ficus's 32.23 bar.

**By class, test, against vden-ficus's 40k errsplit** (gsplat's test row from Job A for reference):

| class | vden 40k | vcol 10k | change | gsplat | vcol's gap |
|---|---|---|---|---|---|
| edges (16% of pixels) | 22.04 | 22.38 | +0.35 | 24.97 | −2.59 |
| edges: rim | 22.01 | 22.33 | +0.32 | 24.89 | −2.56 |
| edges: interior | 22.60 | 23.82 | +1.22 | 27.90 | −4.08 |
| inside (2.2%) | 23.08 | 24.80 | +1.72 | 31.33 | −6.53 |

- **Item 1 is answered: per-vertex colour lifts ficus's inside by 1.72 dB on test**, against drums's +0.47. The
  inside is the class where sharing colour across a vertex's tets helps most.
- The inside's error share falls from 9.7% to 7.2%, so even all of it removed is now worth at most 0.29 dB
  (gain_db). The edges are 92.8% of the error (from 90.3%), and removing them is worth 12.8 dB. They remain the
  PSNR lever, 2.59 dB behind gsplat.

**Tets per stage.** Stage 0 reserved 5796 MiB against vden's 5034. It is the same per-hit cost as on drums
(23.6M hits a render in both arms). So re-mesh 1 was budget-bound at 1.311 (7600 / 5796), where vden took 1.4:

| stage | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| vden | 1,338,748 | 1,437,191 | 1,942,809 | 2,682,469 | 3,726,340 | 5,192,211 | 5,974,630 |
| vcol | 1,338,748 | 1,309,942 | 1,751,938 | 2,398,084 | 3,314,549 | 4,600,641 | 5,961,263 |

- Re-meshes 2 to 5 were growth-bound at 1.4 in both arms, so vcol trailed by 9% to 11% through stages 1 to 5.
- Re-mesh 6 was max_tets-bound in both (6M cap: 1.354 and 1.361), so the final meshes are within 0.2%.
- On ficus, growth_credit would change stages 1 to 5, not the final count. The 10k comparison is at matched final
  tets, with vcol's mid-run meshes smaller.

**Cost.**
- Stage 6 ran at 0.812 s/it against vden's 0.332 (2.4×; drums was 1.9×). Stage 0 ran at 1.029 against 0.389.
- The 10k loop took 6,733 s against vden's 2,527 (2.7×).
- The reference scorer took 315 ms a frame against vden's 226 at 40k.
- Peak NVML was 6668 MiB in stage 6, under the 8000 guard.
- A 40k ficus vcol arm at this rate would take about 5,900 s for the first 9k and about 25,200 s for stage 6, so
  about 8.6 h of loop against vden's 3.5 h.
- colour_rows_guarded isn't in this run's rows: 36d1a89 predates the counter.

**What's next is Book's call.** Item 5 (motion with a Laplacian penalty on top of vcol, on the ball first) was
gated on this run. It targets thin-leaf geometry, which would act on the edges as well as the inside.

## vcol 40k on lego (2026-11-27, campaign GPU, 36d1a89)

**The result.** refine-js-logd-vcol on lego ran the full 40k from 09:10 to 18:35 on the campaign GPU, the card vden-lego
ran on. It completed with no nonfinite stop. The rows are in reports/.../refine-js-logd-vcol-lego/.

| split | vden 40k | vcol 40k | change |
|---|---|---|---|
| test | 32.878 | 33.707 | +0.83 |
| held-out | 33.226 | 33.886 | +0.66 |
| train | 36.959 | 37.177 | +0.22 |
| SSIM (test) | 0.9767 | 0.9819 | +0.0052 |
| LPIPS (VGG) | 0.0263 | 0.0191 | −27% |

- **It is 0.99 short of lego's 34.70 bar.** vden was 1.82 short.
- **The gain generalises.** Test gains +0.83, held-out +0.66 and train only +0.22, the ball's vcol signature. The
  train-to-test gap narrows from 4.08 to 3.47.

**Test by snapshot:**

| | 10k | 20k | 30k | 40k | 10k → 40k |
|---|---|---|---|---|---|
| vden | 32.483 | 32.775 | 32.849 | 32.878 | +0.395 |
| vcol | 33.320 | 33.585 | 33.667 | 33.707 | +0.387 |
| lead | +0.84 | +0.81 | +0.82 | +0.83 | |

- **vcol's lead is a level shift, not a steeper curve.** It is +0.84 at 10k and +0.83 at 40k. The 30k of extra
  training adds +0.387 to vcol and +0.395 to vden. So a 10k vcol arm measures the 40k lead on lego.
- The 10k snapshot reproduces vcol-10k-lego (d05c2ee): 33.320 against 33.318, at 4,795,312 tets against 4,985,240.
  This run's re-meshes differ under 79fd61a's re-mesh cap and measured overhead.

**By class, test, errsplit at 40k** (gsplat's lego test row from Job A for reference):

| class | vden 40k | vcol 10k | vcol 40k | vs vden | gsplat | vcol's gap |
|---|---|---|---|---|---|---|
| edges (21.6% of pixels) | 25.62 | 25.88 | 26.12 | +0.51 | 27.56 | −1.44 |
| edges: rim | 25.53 | 25.53 | 25.69 | +0.16 | 28.09 | −2.40 |
| edges: interior | 25.66 | 26.09 | 26.38 | +0.71 | 27.29 | −0.91 |
| inside (11.3%) | 32.13 | 32.70 | 33.03 | +0.91 | 34.23 | −1.20 |

- **The edges still hold 90.0% of the error** (89.1% for vden), and inside 9.6%. Removing the edges' error is worth
  9.3 dB; removing the inside's is worth 0.64 dB.
- **The rim barely moves.** It is +0.16 over vden, and vcol's 10k rim equals vden's 40k rim. It is now the
  largest gap to gsplat (−2.40), and 39% of the edges' error, up from 36%. Edge interior gains +0.71 and inside
  +0.91: the colour lever acts on the pixels where colour, not the silhouette, is wrong. This matches the ball, where colour
  left the train rim flat.

**Tets per stage.** vcol ran under budget 7600 (limit 8000), and vden-lego under 8200. So
part of the gap in tets comes from the budget, not from vcol's cost:

| stage | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| vden | 1,343,382 | 1,583,602 | 1,941,481 | 2,452,526 | 3,111,817 | 3,958,099 | 5,038,270 |
| vcol | 1,343,382 | 1,224,142 | 1,638,439 | 2,230,443 | 3,067,098 | 3,951,598 | 4,795,312 |

- Stage 0 reserved 6956 MiB against vden's 5972. That left re-mesh 1 budget-bound at 1.093, so stage 1 shrank.
- Re-meshes 2 to 4 were growth-bound at 1.4, and 5 and 6 budget-bound at 1.303 and 1.223.
- vden's six were all budget-bound, at 1.28 to 1.373.
- The final mesh has 4.8% fewer tets than vden's. So the +0.83 is with fewer tets.

**Memory.**
- The fit's NVML peak was 7188 MiB, in stage 0. That is reserved 6956 + 232 overhead, 812 under the 8000 limit.
- Stage 6 peaked at 6844. Every re-mesh had q 1.0 (its peak under its stage's), and the overhead held at 232.
- So stage 0 is the run's peak. (Corrected 2026-11-27: this doesn't carry to ship by total hits; see "Ship vcol-10k's
  stage 0" below.)
- colour_rows_guarded isn't in the rows: 36d1a89 predates the counter.

**Cost.**
- The loop took 32,741 s against vden's 14,556, 2.25×.
- Stage 6 ran 0.829 s/it against 0.381 (2.18×), and stage 0 1.131 against 0.436 (2.59×).
- Scoring took 87 s a snapshot against 76.
- The fit's wall time was 33,334 s, about 9.3 h, against 4.2 h.

**What it says for the bar question.**
- On lego, vcol gains +0.83 on test over vden at 40k, at 2.25× the loop.
- It is 0.99 dB short of the bar, and the rim, which colour doesn't reach, is the largest piece of what's left.
- Drums 40k reruns from 09:10 on 11-28, and ship vcol-10k is queued tonight. The bar question goes to the user with
  those numbers.

## Ship vcol-10k's stage 0: over the guard, and HIT_CHUNK (2026-11-27, 93faafe)

**What happened.** refine-js-logd-vcol-10k on ship (36d1a89, campaign GPU, limit 8000, budget 7600) went over the
8000 MiB guard 41.7 s into the fit, inside stage 0, before any stage record. NVML read 8106 MiB. Its mesh build took
9.5 s, so it failed about 25 to 30 iterations in. I had projected 7,620 to 7,650.

**Why the projection missed** (an inference: no row records hits per band).
- The vertex-colour path renders and differentiates a view in four bands of 100 pixel rows (BAND_ROWS, at 400 px).
  Within a band, its per-hit torch work all runs at once:
  - the barycentrics, the float64 end values and the [M, 4, 3] corner gathers;
  - in the backward, the autograd graph over all of these and its gradients.
  That transient is hundreds of bytes a hit. So stage 0's peak follows the largest band's hits, not the view's
  total.
- The projection scaled ship's vden stage 0 by the view's total hits (28.2M against lego's 26.3M). That is the
  wrong quantity.
- Ship's frame is filled nearly edge to edge in rows ~200 to 380 by the water dish (figures/r_0), so its hits pile
  into two bands, perhaps 35 to 40% of a view's in the largest. Lego's object is narrow and spans all four bands.
- A rough fit to the four scenes' stage-0 rows (vcol less vden allocated, and lego's peak) puts the transient at
  about 450 B a hit. On that fit, ship's largest band of about 10.5M hits gives an allocated peak of about 6.7 GB.
  The 1.0 to 1.4 GB pool slack the other runs show puts its reserved peak at about 8.0 GB, which is the overrun.
- The vcol 40k on lego section's memory note ("as projected for ship's vcol-10k") read lego's stage 0 as support
  for this method. It wasn't: lego's bands are not ship's. That line is corrected.

**Drums at 09:10 on 11-28 is unaffected** (36d1a89, budget 7600, as planned). Its stage 0 is measured, not
projected: drums vcol-10k's stage 0 on the campaign GPU reserved 6876 MiB with NVML 7116. That is the same mesh, seed and
views, and it covers every view over 1500 iterations. Later stages are under 79fd61a's re-mesh cap. Lego 40k on
36d1a89 peaked at 6844 in stage 6.

**The fix: HIT_CHUNK (trainer.py).**
- Per-vertex colour's per-hit torch work now runs at most HIT_CHUNK (4M) hits at a time within a band.
  - The forward concatenates the chunks' tau and effective colours for the band's unchanged kernel call. Each hit's
    values are its own, so the image is bit for bit the unchunked one.
  - The backward takes the kernel's inputs from the same chunked, graph-free pass, calls the kernel, then builds
    and back-propagates the graph chunk by chunk. Only the order of the float32 sums into the vertex logs and corner
    colours changes.
  - A band within one chunk takes the old path, gradients bit for bit included.
  - Per-tet colour (vden) doesn't chunk.
- No recipe key changes.
- The cost is one extra graph-free per-hit pass in a chunked band's backward. That is an estimated +10 to 20% s/it
  where bands exceed 4M hits.
- Tests (CPU, HitChunkTest), at chunks of 1, 7, the band less one and the band:
  - images bit-identical, for float32 and float64, every colour term, and with and without jitter;
  - gradients within 1e-5 (float32) and 1e-12 (float64);
  - the whole-band chunk bit for bit;
  - vden bit for bit;
  - the guard's forward count unchanged.
- **The expected stage-0 peak for ship.** On the same fit, the transient is at most about 1.8 GB at 4M hits, plus
  about 0.4 GB of band-wide per-hit arrays. That puts NVML at about 5.5 to 6.5 GB, 1.5 GB or more under the guard.
  The first minute of the run measures it, since the overrun came within 42 s.
- **What changes for ship's mesh.** The re-mesh budget reads measured memory. With stage 0 lower, re-mesh 1 should
  be growth-bound at 1.4 instead of lego's budget-bound 1.093, and later stages will grow further. So ship vcol's
  tets per stage won't follow lego, drums and ficus's pattern on 36d1a89. There is no unchunked ship run to compare
  against: it can't run on this card. Its tets per stage go next to vden-ship's when it reports. Book accepted this
  (2026-11-27). vden-ship r3 ran on the second GPU under budget 8526, so that comparison is card- and budget-relative
  anyway.

## Ship vcol-10k r2, its control, and the floater cone (2026-11-27, campaign GPU, 93faafe and e14302f)

**r2 against vden r3.** Ship vcol-10k r2 (93faafe, guard 8000, budget 7600) ran clean. Stage 0 peaked at NVML 6128
MiB, inside HIT_CHUNK's expected 5.5 to 6.5 GB. Against vden-ship r3's 10k snapshot (second GPU, guard 9000, budget
8600):

| at 10k | tets | test | held-out | train | LPIPS |
|---|---|---|---|---|---|
| vcol r2 (campaign GPU) | 3.13M | 28.837 / .8947 | 28.969 / .8946 | 31.831 / .9250 | .106 |
| vden r3 (second GPU) | 4.15M | 29.042 / .8894 | 29.113 / .8919 | 32.546 / .9454 | .109 |
| vden control (campaign GPU, e14302f) | 3.17M | 28.828 / .8869 | 28.894 / .8892 | 32.142 / .9395 | .113 |

- Every re-mesh of r2 was budget-bound (Book's reading: an effective budget of about 7,250 in stages 1 to 5).
  HIT_CHUNK section's guess that re-mesh 1 would turn growth-bound was wrong: r2 went 1.34M to 1.43M.
- Tets per stage: r2 1.34 / 1.43 / 1.76 / 2.22 / 2.51 / 2.73 / 3.13M; the control 1.34 / 1.34 / 1.80 / 2.31 / 2.61 /
  2.84 / 3.17M; r3 1.34 / 1.60 / 2.17 / 3.00 / 3.56 / 3.96 / 4.15M. An earlier partial run, vden-ship-r2 (8bca348,
  second GPU, the same 7600 budget, killed in stage 4 before 79fd61a's re-mesh cap existed), had 1.34 / 1.41 / 1.88 /
  2.43 / 2.92M: the budget, not the colour layout, sets ship's mesh.
- Loops: r2 11,980 s, the control 3,612 s (3.3x; stages 1 on at 1.08 to 1.21 s/it against 0.31 to 0.39).

**The control's verdict (Book's question: how much of −0.205 is tets against vcol).** At the same card and budget,
vcol and vden tie on PSNR: test +0.009, held-out +0.075, train −0.31; vcol leads on SSIM (+.0078 test) and LPIPS
(.106 against .113). So r2's −0.205 against r3 is the card and budget (the control is −0.214 under r3), and ship is
the one scene where vcol's gain does not show in PSNR (lego +0.84 at 10k, ficus +0.29, drums +0.22, ship +0.01).
Swapping one errsplit class of the control's into r2 (mean per-view PSNR, test, 10k):

| class | r2's change with the control's error | errsplit PSNR, r2 / control |
|---|---|---|
| outside | +0.146 | 30.65 / 33.24 |
| edges | −0.080 (rim 21.31 / 21.69, interior 22.64 / 22.47) | 21.95 / 22.08 |
| inside | −0.088 | 28.52 / 28.23 |

vcol wins inside and on edge interiors and loses the rim and the background by about the same total.

**The outside loss is a cone of floaters under the dish, worse in vcol.**
- All of it, in all three runs, is in the low test arc r_80 to r_119 (outside SSE per 20-view block: r2 9,323 and
  5,116; the control 5,258 and 2,703; r3 5,137 and 2,850; every other block about 0). Totals: r2 14,439, the control
  7,962, r3 7,988.
- errsplit's figures (r_90, r_95, r_100; reports/.../ship-outside-figs/): a cone hanging below the dish base in every
  run, multi-coloured speckle in vcol, sparser and paler in vden.
- The arc is where the camera gap is largest: r_90, r_95 and r_100 sit at elevation 8.3, 7.5 and 7.1° (the fitted
  cameras reach down to 8.1°), 22.5, 19.1 and 17.4° from the nearest fitted camera (the test median is 7.5°). Other
  low views with a fitted camera nearby show none of it.
- undercone.py (900e751; 10 arc views, all 90 fitted views; reports/.../undercone-ship/summary-tables.txt):

| arc pass | vcol r2 | vden control |
|---|---|---|
| floater weight w_out (px) | 15,675 | 25,931 |
| share with background weight under 0.01 px in every fitted view | 0.666 | 0.309 |
| share in the carved hull / margin / outside it | .604 / .126 / .271 | .329 / .221 / .450 |
| share on grown tets (a re-mesh vertex) | .597 | .616 |
| weighted mean corner log density (init −3.0) | 0.405 | −0.763 |
| centroid z, median (lowest fitted camera at 0.570) | −0.638 | −0.593 |

- So the control has more floater weight but half the error: its floaters are pale against the white
  background, vcol's are dark and coloured. The loss is the floaters' colour, not their amount.
- Two thirds of vcol's floater weight is in tets no fitted view sees against the background, inside the carved hull
  under the dish: unconstrained space, where per-vertex colour (shared with the dish's visible vertices) carries
  colour no photo asked for. Under vden those tets keep their per-tet initial grey. 85% of vcol's floater weight is
  on tets with no fitted camera below their centroid, and every fitted camera is above the dish base.
- Remedy 1's rule cost (the tet rule, emptying what fitted views see under eps): at eps 0.1 it would take .453 of
  vcol's arc floater weight for 2.2e-3 of ship's test-object and 1.8e-3 of its held-out-object weight (all views:
  2.0e-3 and 1.8e-3). The vertex rule is far cheaper and far weaker (eps 0.1: .0022 of the floaters). A finding
  for later, parked by decision 25: the tet rule at eps 0.1 removes 45% of ship's arc floater weight for 0.2% of its
  test-object weight, over the 0.1% bar and unchecked on lego, ficus and drums (their rule-cost runs were dropped).
- undercone.py peaked at 9,808 MiB on the campaign GPU with no guard: a diagnosis tool that uses the card gets a memory
  cap before its next run (Book).

**Known issue: the start hull carves with the held-out silhouettes.** hull.py's visual hull uses every train-split
image, the ten held-out views included, so held-out was never fully held out of the start mesh in any hqref run
(and the ball's held-out rim screen shares it). Test and the photo bar are untouched by it. Decision 25 keeps the
hull as it is (every comparison shares it); the reference's freeze documents it.

**What the reference's freeze documents (decision 25: no new fits).** The reference fits are lego vcol 40k and drums
vcol 40k on 36d1a89, ficus vcol-10k r2 on 36d1a89, and ship vcol-10k r2 on 93faafe: a mix of 10k and 40k, and two
shas that differ only by HIT_CHUNK (images bit for bit; gradients by float32 sum order); plus the hull issue above.
The control's held-out score (28.894) goes in the book beside ship's reference.

## Item 5: motion with a Laplacian on top of vcol, on the edge ball (2026-11-27, node CPU, 46bf7c2)

**Verdict: parked. No λ passes Book's bar, so there is no card run.** The blocker is held-out rim. It is +0.13 to
+0.18 in every arm, against a bar of +0.5.

**The screen.** lindens.fit_frozen with per-vertex density, per-vertex colour (const term) and 6000 iterations, on
the three b60 meshes (seeds 0–2). The arms are:
- C: fixed vertices;
- M0: moving vertices at move_lr 0.001 with no Laplacian;
- L0.1, L1, L10: the same motion with a Laplacian on the displacement at λ 0.1, 1 and 10.

The Laplacian is the Dirichlet energy of pos − start over the mesh's unique edges, normalised by the mean edge
squared. move_guard is unchanged: it reverts any tet under 10% of its starting volume, up to 3 passes. eval ran all 15
rows on the node CPU (nice 19, 2 threads each, three serial jobs side by side, beside lego 40k on the card). The rows
and their /usr/bin/time files are in reports/.../ball-item5/.

C reproduces the earlier vcol const control (ball-vcolor-cheap const-0): test 31.591 against 31.590, with the same
rim, interior, edges and inside. Test PSNR by seed, with the arm's mean:

| arm | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| C | 31.591 | 30.858 | 31.196 | 31.215 |
| M0 | 31.898 | 31.539 | 31.706 | 31.714 |
| L0.1 | 31.965 | 31.502 | 31.814 | 31.760 |
| L1 | 31.838 | 31.367 | 31.804 | 31.670 |
| L10 | 31.673 | 30.993 | 31.389 | 31.352 |

Change against C, paired by seed, mean ± s.e. over 3 seeds (dB):

| arm | part | overall | edges | rim | interior | inside |
|---|---|---|---|---|---|---|
| M0 | test | +0.50 ± 0.11 | +0.46 | **+0.55 ± 0.13** | −0.37 | −0.26 |
| M0 | held-out | +0.06 ± 0.13 | +0.11 | **+0.13 ± 0.16** | −0.18 | −0.01 |
| M0 | train | +1.17 ± 0.05 | +1.18 | +1.27 ± 0.07 | +0.23 | +0.49 |
| L0.1 | test | +0.55 ± 0.09 | +0.50 | **+0.58 ± 0.10** | −0.19 | −0.13 |
| L0.1 | held-out | +0.14 ± 0.05 | +0.17 | **+0.18 ± 0.08** | +0.03 | +0.08 |
| L0.1 | train | +1.20 ± 0.04 | +1.21 | +1.33 ± 0.07 | +0.08 | +0.20 |
| L1 | test | +0.45 ± 0.11 | +0.44 | **+0.49 ± 0.11** | −0.07 | +0.06 |
| L1 | held-out | +0.13 ± 0.01 | +0.16 | **+0.18 ± 0.02** | −0.02 | +0.15 |
| L1 | train | +0.82 ± 0.06 | +0.84 | +0.92 ± 0.08 | −0.01 | +0.06 |
| L10 | test | +0.14 ± 0.03 | +0.14 | **+0.15 ± 0.04** | −0.03 | +0.11 |
| L10 | held-out | +0.12 ± 0.07 | +0.14 | **+0.15 ± 0.08** | −0.02 | +0.02 |
| L10 | train | +0.20 ± 0.04 | +0.22 | +0.24 ± 0.04 | −0.02 | +0.04 |

Held-out rim by seed:
- M0: +0.13, +0.41, −0.15;
- L0.1: +0.21, +0.30, +0.04;
- L1: +0.22, +0.18, +0.14;
- L10: +0.28, +0.17, +0.01.

The outside class's dB swings, for example −2.3 on M0's test or +4 to +8 on held-out and train, sit at 55–73 dB on
0% to 0.6% of the error, so they are left out of the table.

**Book's bar, per arm** (against C, mean over 3 seeds; a dash is a pass):

| arm | test rim ≥ +0.5 | held-out rim ≥ +0.5 | held-out rim > 0 every seed | test ≥ C | test inside ≥ −0.1 | 0 inverted | passes |
|---|---|---|---|---|---|---|---|
| M0 | — | +0.13 | −0.15 on seed 2 | — | −0.26 | — | no |
| L0.1 | — | +0.18 | — | — | −0.13 | — | no |
| L1 | +0.49 | +0.18 | — | — | — | — | no |
| L10 | +0.15 | +0.15 | — | — | — | — | no |

**The train-vs-held-out rim gap** (ruling 3: train rim's change, then held-out rim's):

| arm | train rim | held-out rim | gap |
|---|---|---|---|
| vden motion, move 0.001 (parked screen) | +1.27 | +0.08 | 1.19 |
| M0 | +1.27 | +0.13 | 1.14 |
| L0.1 | +1.33 | +0.18 | 1.15 |
| L1 | +0.92 | +0.18 | 0.74 |
| L10 | +0.24 | +0.15 | 0.09 |

- **The Laplacian closes the gap by taking the train gain away, not by lifting held-out.** Held-out rim stays at
  +0.13 to +0.18 from λ 0 to 10. Train rim falls from +1.33 to +0.24. Test rim falls with train: it is +0.55 to
  +0.58 at λ ≤ 0.1, +0.49 at 1 and +0.15 at 10. So the part of the motion that a smoothness penalty removes is the
  part test also gets. On the ball, held-out rim has no λ at which it moves.
- **Per-vertex colour doesn't change motion's signature.** M0 on vcol gives +1.27 / +0.13, against vden motion's
  +1.27 / +0.08, with test rim +0.55 against +0.52. Motion on top of colour adds roughly what motion alone adds.
- **L0.1 is the best arm on test** (+0.55, every seed ≥ +0.37) **and fails on two counts**: held-out rim +0.18,
  and test inside −0.13. Its test interior falls by 0.19. L1 keeps the inside (+0.06) and holds held-out rim above 0
  on every seed, the steadiest arm (s.e. 0.02), but its +0.18 is about a third of the bar.
- **Test and held-out still disagree**, as in the vden screen. The test gain at λ ≤ 1 is about 3× held-out's.
  Held-out has 6 views against test's 16, but L1's held-out s.e. is 0.02, so this isn't noise. The camera gap
  below is the likely reason.

**Geometry and steering** (reported, not gated):
- inverted_tets is 0 in every row.
- tets_under_floor is 1 in M0-2 only (min volume ratio 0.094: the guard's 3-pass cap). Every other moving row ends
  at the 10% floor (0.100), except L10-0 at 0.42.
- Displacement in mean edges (median / p99 / max over the seeds):

  | arm | median | p99 | max |
  |---|---|---|---|
  | M0 | 0.13 | 0.39–0.41 | 1.12–1.54 |
  | L0.1 | 0.09 | 0.24–0.25 | 0.42–0.64 |
  | L1 | 0.07 | 0.17–0.20 | 0.25–0.41 |
  | L10 | 0.02 | 0.05–0.07 | 0.08–0.11 |

- Guard reverts over 6000 steps:
  - M0: 5.75M–6.00M, about 970 a step (vden motion about 1,050), and 2.3–3.0 passes a step;
  - L0.1: 0.77M–0.88M;
  - L1: 0.19M–0.26M;
  - L10: 33k–90k.

  So the Laplacian takes over the steering from the guard: from λ 0.1 the floor refuses a seventh as much.
- height_rel_min (the per-tet smallest height over its median) at the start is 0.0060, 0.00096 and 0.0086 by seed.
  At the end:
  - M0: 0.0021 / 0.00091 / 0.0023;
  - L1: 0.0026 / 0.00070 / 0.0026;
  - L10: 0.0042 / 0.0012 / 0.0025.

  So motion thins the meshes' thinnest tets, and less so as λ rises.
- colour_rows_guarded is non-zero only on seed 1: M0 1, L1 11 and L10 18 rows. Seed 1's mesh starts 6× thinner than
  the others (0.00096), so the zero-sum rows come with the slivers, as on ficus. It is 0 in every C row and in every
  row on seeds 0 and 2. Every row is finite.
- Laplacian energy rises over the fit at every λ. Its mean over the first 100 steps against the last 100:
  - L0.1: 0.0007 → 0.0023;
  - L1: 0.00011 → 0.00024–0.00031;
  - L10: 0.000011 → 0.000012–0.000019.

**Cost.**
- C took 589–759 s a fit. Moving rows took 1,065–1,365 s, about 1.8× C1 and C2, which ran under the same
  three-job load. C0 ran alone.
- Peak RSS was 0.87 GiB for C and 0.95–0.98 GiB moving.

**Parked, with the numbers above.** Item 5 stops here (Book's ruling 2: no λ passes, no card run). What the ball
says: at fixed connectivity, vertex motion's rim gain is fitting the views it trains on. A Laplacian at any strength
trades that gain away without moving held-out rim. Per-vertex colour underneath doesn't change this.

### Why test rim gains about 0.5 and held-out about 0.15: the ball's camera gap (2026-11-27, desk work)

This comes from edgeball.cameras and HOLD, measuring each view's angle to the nearest fitted (non-held-out) train
camera, as seen from the ball's centre. There are no renders and no fits.

- **The held-out views are all on the lowest ring, and they are the furthest views from the fitted cameras.**
  - HOLD is 3, 9, …, 33: every sixth train view from the fourth. Train view k sits on ring k mod 3, and those are
    all 0 mod 3, so all six held-out views are on the 0.15 rad ring.
  - Holding them out leaves that ring with 6 fitted views 60° apart, against 12 on each of the other two rings.
  - Each held-out view sits midway between two fitted views, 18.5° from the nearest. All six are the same.
- **Test views are mostly close to fitted cameras.** Ten of the 16 are on the 0.45 and 0.8 rings, which keep all 12
  fitted views, and those ten are 2.6° to 10.5° from the nearest. The six on the low ring are 10.4° to 20.4° away
  (mean 15.9°). Over all 16, the median is 10.1° and the mean 10.1°.
- **So the split that is further from the fitted cameras gains less**, which is what a lever that fits the trained
  views would do. Most of the test gain could come from views within about 10° of a fitted camera.
- **What's on disk can't settle it.** The rows hold only each split's totals, with no per-view or per-ring numbers.
  On the ball, the camera gap is also tied to elevation: every held-out view is a low, near-horizontal view, so a
  low-ring effect would look the same. A per-view errsplit of an existing fit would separate the two, but it would
  need a rerun to save the renders. Nothing is queued: with item 5 parked, it doesn't change a decision.
- **This doesn't say how motion would do on the real scenes.** Their test-to-train camera gap isn't measured here.
  The ball's 30 fitted views are also sparser than lego's 90.

### The edge list after item 5

**With item 5 parked, no candidate is left on the edge list.** insidegap named item 5 as the remaining candidate,
and it has now failed. Every other lever is settled:
- per-vertex colour (lever 1) is in, evidence-gated for the freeze (decision 23);
- the distortion loss and P2 (rim candidates 2 and 1) are parked;
- motion is parked twice: per-tet colour on vden, and now with a Laplacian on vcol;
- refit on the final mesh is closed (Book);
- a colour field (lever 2) can't reach the rim, which is geometry (lego's interior-share check);
- the later SH start, the sh1 penalty and SH degree 2 or 3 targeted view dependence. insidegap found that ficus's
  inside gap doesn't depend on camera gap, and degree 2 or 3 is "not now" (MEMO-capacity).

Nothing else on the list is waiting to be screened. **The bar question goes to the user** with the vcol 40k
numbers: lego's is in ("vcol 40k on lego" above), and drums reruns on the campaign GPU from 09:10 on 11-28, after
the second GPU fault.
