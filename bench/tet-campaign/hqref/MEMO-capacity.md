# What closes lego's remaining gap after logd + move5: memo (no code)

Book's ask (2026-11-23), desk work, no card. Lego's bar is 34.70. For each lever: bytes per tet, the tets that
fit the budget, s/it, code size, and the evidence we have. A ranked list of at most three arms ends it, each one
change on the logd base (`refine-js-logd`, 40k).

## Where the gap is

| run (40k, 6M tets) | test | held-out | train | train - test |
|---|---|---|---|---|
| refine-js-logd-lego | 31.64 | 31.85 | 36.18 | 4.54 |
| refine-js-tau-lego | 31.76 | 31.95 | 36.35 | 4.59 |
| gsplat p1 (bar + 1 dB) | 35.70 | | 39.5 | 3.8 |

(2026-11-26: the 39.5 is unsourced. The p1 runs record no train PSNR; see MEMO-edges, "the gsplat train PSNR is
unsourced".)

- Train is 3.3 dB short of gsplat's. The train-test gap is 0.7 dB wider than gsplat's. So about 3.3 of the 4.1 dB
  test shortfall is fitting capacity, and 0.7 is generalisation. Held-out tracks test within 0.2.
- The curve flattens: from 30k to 40k test gained +0.06 and train +0.23. More iterations alone won't close it.
- **Lego's 6M is the `max_tets` cap, not memory.** Growth stopped with reason "max_tets" at stages 5 and 6.
  Peak reserved was 6122 and 6582 MiB, against a 6800 budget. Ship, with more hits a tet, is the scene the
  budget binds (b7200: reason "budget" from stage 3, 3.83M tets, 7472 MiB reserved).

## Where the memory goes

A least-squares fit over 30 stage records (lego and ship, the CUDA trainer, tet colour; residual at most
245 MiB allocated, 517 reserved):

- allocated MiB = 476 + 414 per M tets + 104 per M hits (in the render with the most hits);
- reserved MiB = 789 + 422 per M tets + 130 per M hits.
- That is about **440 B per tet and 110 to 140 B per hit**.
- On lego the hits grow slowly with the tets: 17.5M at 3.2M tets, 22.3M at 6M, about 11.4M + 1.8 per tet.
  So reserved is about 2270 + 656 MiB per M tets.

The per-tet part, item by item (tet colour, log density):

| item | B/tet |
|---|---|
| params: density 4, sh0 12, sh1 36 | 52 |
| their gradients | 52 |
| Adam m and v (float32) | 104 |
| prepared mesh: normals 48, offsets 16, heights 16, centroids 12, tets int64 32 | 124 |
| face pairs (int64 [~2T, 2]; built in set_mesh even with tv off) | 32 |
| per render: screen boxes (4 x int64), SH colours and their autograd temporaries | about 80 |
| **sum** | **about 440** |

The per-hit part is about 110 B against the 12 B the trainer keeps a hit for the backward (hits_max_mib is
265 at 6M). The rest is band-local: int64 pixel and tet copies, the sort key, the argsort and the gathered
copies. These are sized by the band (100 rows), not the image. At 22M hits it is about 2.3 GB. This split is
inferred from the fit, not measured. A one-view memory probe at BAND_ROWS 100 and 25 would settle it in
minutes.

## 1. Corner (linear) colour

- **Bytes.** corner_sh is [T, 4, 4, 3], 48 floats (192 B) against tet colour's 12 floats (48 B).
  - Times four (value, gradient, two moments): +576 B a tet.
  - The corner render's [T, 4, 3] colours and their temporaries: about +250 B.
  - About **1260 B a tet**, nearly three times tet colour.
  - The CUDA trainer still keeps 12 B a hit; it recomputes the barycentrics.
- **Max tets.** Under 6800 MiB reserved, about **3.1M**; under 7200, about 3.4M.
  - Corner at 6M would need about 9 GB. So `corner_at` on today's logd run would not fit after the switch.
  - A fair arm is corner at about 3M against tet colour at 6M, at equal memory. That is the real question:
    is linear colour worth half the tets?
- **s/it.** Corner costs about 1.5x a hit: refine-corner-lego went from 0.241 to 0.366 s/it at the switch on
  tetref, and COLOR_FACTOR is 1.5. At 3M tets (about 17M hits) that is about 0.18 s/it, today's logd rate.
- **Evidence.** refine-corner-lego (tetref, 1.22M tets, lr_sh1 5e-3):
  - Test went from 27.02 at the switch (9000) to 27.38 at 16000, +0.36. Train went +1.03.
  - The tet phase before it gained +0.16 over 3000 iterations (6000 to 9000), so a tet-colour continuation
    would have gained perhaps +0.15 to +0.25 of those 7000. Corner's own share is likely **+0.1 to +0.2 at
    1.2M**, and mostly train.
  - Nothing at 3M or 6M.
- **When.** `corner_at` must come after the last re-mesh. fit.check refuses earlier, because refine.remesh
  doesn't carry the corner layout.
  - Corner from the start would need a corner-layout transfer in remap: a day with tests.
  - With moving vertices, the swap transfer too.
  - So the config-only arm is corner_at 9000 (right after refine.until) with max_tets 3M.
- **Code.** None for that arm. A day for corner from the start.
- **Verdict.** A real trade at equal memory, sign unknown. Worth it after the memory cuts in lever 3, which
  would put corner near 4M.

## 2. SH degree 2 or 3

- **Bytes.** Degree 2 adds 15 floats, about +240 B a tet with gradients and moments, plus temporaries: about
  730 B a tet. Degree 3 adds 36: about 1070 B.
- **Max tets.** About 4.8M (degree 2) and 3.6M (degree 3) under 6800.
- **s/it.** Nearly unchanged. The CUDA kernel takes per-tet RGB; the SH is evaluated in PyTorch (tv.colors).
- **Code.** Trusted. tv.sh_rgb, spec.py, the model format and start2 all assume degree 1. That is a reference/
  change (freezepkg CODE_DIRS), so it needs Book's and the user's go, and calib again. 2 to 3 days.
- **Evidence for a view-dependent error.** r_0's left band of brown bricks.
  - The render is darker than the photo by 0.03 to 0.05 on average over the band's object pixels: R -0.031,
    G -0.043, B -0.050 in logd. On the hottest pixels it is 0.055 to 0.086.
  - Blue is the largest and the shift is smooth, so a missing whitish sheen fits. The band's error heat is
    about twice the rest of the object's.
  - The same bias is in all six lego runs with an r_0 figure: refine-lego, refine-cuda, cuda-jitter-40k,
    sh1lo, logd and tau. That covers −0.028 to −0.031 in red at lr_sh1 5e-3 and 5e-4 alike.
  - Ten times SH1's rate leaves it unchanged, so degree-1 freedom doesn't fit it. A lobe too sharp for degree 1
    would do that. So would faces too few train views see well.
  - It is about 2% of r_0's pixels at about 0.05: about 7% of r_0's squared error. Fixing it fully would give
    r_0 about +0.3 dB, less on average.
- **The check before any SH work** (card, minutes, no test photos). Render the band region on the train views
  around r_0's direction and on the nearest held-out view.
  - Fitted on train and missed on held-out means interpolating a specular lobe: SH degree.
  - Missed on train too means coverage or geometry.
  - errsplit on logd's test renders (CPU, minutes) says whether colour error ("inside") has grown since
    refine-lego. Edges carried 85.9% of the error at 28.44 and inside 13.4%.
- **Verdict.** Not now. At most a few tenths on lego (BAR.md's 0.2 to 0.5, more on ship), trusted code, and
  the one candidate error doesn't respond to SH1's freedom.

## 3. Memory headroom for more tets

- **Headroom today, no code.** max_tets is the binding limit on lego.
  - With the fit above, about **6.9M** fit under 6800 MiB reserved, and about **7.5M** under 7200.
  - b7200 ran clean on ship at 7472 MiB reserved on the same card, so 7200 is proven.
  - s/it grows about 0.02 per M tets (0.147 at 4.5M, 0.178 at 6M): about 0.21 at 7.5M, 40k in about 2.4 h.
- **Cuts, by size and risk:**

| cut | saves | code | risk |
|---|---|---|---|
| face pairs only when tv is on (logd refuses tv) | 32 B/tet | a few lines in set_mesh | none |
| tets int32 in the prepared mesh | 16 B/tet | small, but tetref.prepare is reference/ | trusted code |
| Adam first moment in bfloat16 (second stays float32) | 26 B/tet | a custom Adam, about 60 lines and tests | small |
| both moments 16-bit | 52 B/tet | same | v underflows for small gradients: no |
| BAND_ROWS 100 to 50 or 25 | up to about half the per-hit transient, about 1 GB at 22M hits if the fit's split holds | one constant, plus the memory probe | about 5% more s/it from smaller kernels (to measure) |

- With pairs, bf16 m and BAND_ROWS 50: about 380 B a tet and about 70 B a hit. That is about **9M tets**
  under 7200, and corner colour near 4M.
- **Is "more tets" worth anything now?** The old verdict ("about 0 now", BAR.md lever 8) was taken in the
  memorising regime: refine-lego, train 39.9 and test 28.4.
  - Today train is short, and logd made the surfaces sharp: 10.3% of the region's tets are at opacity ≥ 0.9,
    against almost none under softplus.
  - So the error should sit at edges, where resolution is what's missing.
  - b7200 (ship, +11% tets, softplus) gave +0.03 test against the same recipe at budget 6800 (BAR.md).
  - That was ship, budget-bound and soft. There is no lego evidence at sharp densities. One config-only arm
    answers it.

## 4. From Radiant Foam and Radiance Meshes, not yet tried

- **Placement on the error (Radiance Meshes).**
  - Per-tet SSIM and variance error scores, and the new vertex where the two worst rays through a tet pass
    closest, instead of Dirichlet(2) at random in the tet.
  - Our score already ranks by the probe's error mass; the placement is what differs.
  - At a binding tet cap, putting points on edges is the cheap way to buy edge resolution.
  - About a day: rays per tet from the probe pass, a closest-point solve, tests. No trusted code.
  - BAR.md guessed 0.3 to 1 dB. No measurement.
- **Redistribution at the cap.**
  - Refinement stops at 9000 (22% of the run); Radiant Foam densifies to half.
  - At the cap, a later stage can only re-place what pruning frees: stage 6 added 1475 and pruned 823.
  - Pruning by render weight (saturation.py's per-tet weights, 0.01 px) instead of opacity would free real
    room. 5.12M of 5.99M tets reach 0.01 px, so about 0.87M carry less than 0.01 px each over 200 test views:
    together under 0.1% of the 1.02e7 px total. (An arm would take the weights over train views, never test.)
  - Re-placing those 0.87M (15%) on the error is free capacity. Hours of code plus refine.until 20000.
  - It pairs with the placement change.
- **Learning-rate schedule.** Ours decays exponentially to lr_final 0.1. Radiant Foam's is cosine, density 0.1
  to 0.01 and SH 5e-3 to 5e-4, over 20k. Ours keeps lr_density at 0.05 times 0.1 to the end.
  - With logd the density parameter is a log, so one step of 0.005 late in the run is a 0.5% change in
    sigma. That is fine.
  - No evidence the schedule binds. Not worth an arm on its own.
- **SSIM-weighted score.** Our loss already has SSIM at 0.2. Scoring tets by per-tet SSIM is part of Radiance
  Meshes' placement above, not a separate lever.

## Ranked: at most three arms, each one change on the logd base

First, free: errsplit on logd's 40k test renders (CPU, minutes). If edges still carry most of the error, the
order below holds. If "inside" has grown past about 30%, arm 3 moves up.

1. **refine-js-logd-t75: max_tets 7.5M with budget_mib 7200.** Config only.
   - About 2.4 h loop, 0.21 s/it.
   - It answers whether tets still buy test PSNR at sharp densities.
   - A guess of +0.1 to +0.3.
   - If it gains, the memory cuts (pairs, bf16 m, smaller bands: about 9M) and arm 2 become the next steps.
     If not, edge resolution isn't the limit, and colour (arm 3) is.
2. **refine-js-logd-place: error-placed points plus weight-based redistribution to refine.until 20000.** About
   a day of code, no trusted code, one arm at today's 6M.
   - It buys edge resolution at a fixed cap, the cheapest form of "more tets".
   - BAR.md's 0.3 to 1 dB is a guess; I'd say 0.2 to 0.5.
   - If it is to stay one change, placement first and redistribution as its follow-up.
3. **refine-js-logd-corner3m: corner_at 9000 with max_tets 3M.** Config only, about 2.5 h.
   - Linear colour at equal memory: Radiance Meshes' colour model against half the tets.
   - −0.3 to +0.3, sign unknown.
   - Its answer decides whether corner is worth the memory cuts and a day's corner-layout re-mesh code.

Not now: SH degree 2 or 3 (trusted code, a few tenths at most, the one candidate error is unmoved by SH1's
rate; its train-versus-held-out band check first). Longer fits (+0.06 in the last 10k).

## The free checks' results (2026-11-23, eval, on a75a0e4)

- **errsplit, logd 40k test**: edges 88.9% of the error (24.62 dB), inside 10.7% (31.03), outside 0.4% (52.64).
  - refine-lego's edges share was 85.9% at 28.44.
  - Inside is far under 30%, so corner3m stays held.
  - Edges are the error, even more than before: arms 1 and 2, and move5, aim there.
- **band_check, r_0's brick band**: 54,894 band tets.
  - Held-out views near it (38–43°: r_75, r_45, r_15) are clean: bias within ±0.007, band MSE 0.88 of the
    rest's.
  - The fitted views nearest r_0 are not. Pooled, band MSE is 9.4 times the rest's and the bias is −0.023,
    −0.029, −0.034.
  - It is concentrated in four of the eight:
    - r_27 (8°): −0.15, −0.19, −0.21;
    - r_61 (0.4°, r_0's own direction): −0.025, −0.034, −0.041, the same as r_0's test bias;
    - r_67: −0.03, −0.04;
    - r_12: −0.02.
  - r_11, r_79, r_57 and r_50 (10–18°) fit to within 0.003.
  - So the band is **not fitted on the train views themselves**, in a tight cluster of directions, while
    neighbours 10° away fit. That is view-dependent appearance sharper than degree-1 SH, a highlight, not
    coverage and not a generalisation failure.
  - The test views in that cluster inherit the training misfit.
  - It is confined to the cluster, so SH degree 2 or 3 would buy train PSNR there and a little test PSNR on
    r_0-like views. It stays "not now". If it comes back, the evidence is this table.
- **haze**: the haze is not an error source, it is object content the hull misses.
  - Outside-hull weight (held-out) is 79.5% near-white, and its darkening D is 0.0004 to 0.003 a pixel.
  - "white" changes held-out by −0.013.
  - "zero" loses 0.54 held-out and 2.0 train, mostly in the inside class (−1.01 held-out).
  - Tets whose centroids sit outside the 128³ carved hull carry real object pixels: boundary-straddling tets,
    or parts the hull carves away.
  - No lever here. Placement or pruning by the hull alone would hurt.
  - The base held-out PSNR (31.85) matches score.py's, a cross-check of haze.py's renders.

## Arm 1's result: more tets is not the lever (2026-11-24)

refine-js-logd-t75-lego reached 6.96M tets (+16%), budget-held at stage 6 (7180 MiB reserved). The stage fit
had put about 7.5M under 7200; it under-predicted reserved memory by about 340 MiB, inside its residual.

| at 40k | test | held-out | train |
|---|---|---|---|
| refine-js-logd (6.00M) | 31.638 | 31.85 | 36.18 |
| refine-js-logd-t75 (6.96M) | 31.614 | 31.82 | 36.28 |

- A million more tets moved even train by only +0.10.
- So the 3.3 dB fitting shortfall is not tet count. It is where the tets are and what each one can represent.
- Drums and ficus (logd, 40k; eval) were also capped by max_tets, not memory, and their test PSNR flattens
  after 10k while train rises: +0.14 and +0.07 test from 10k to 40k, train-test gaps of 3.5 and 5.7 dB.
- **No more capacity-only arms** (Book). The memory cuts in lever 3 are shelved.
- Arm 2 stays at 6M, as redistribution: placement on the error, not more points.
- Its score must not just feed the train views' memorisation (below).

## The aliasing check (2026-11-24, eval, on 55c2911)

logd-lego 40k, 50 test views, k x k stratified supersampling box-averaged (aliasing.py):

| k | PSNR | outside | edges | inside | edges' error share |
|---|---|---|---|---|---|
| 1 | 31.648 | 53.42 | 24.63 | 31.02 | 0.889 |
| 2 | 32.258 | 54.15 | 25.11 | 31.65 | 0.892 |
| 4 | 32.279 | 54.30 | 25.13 | 31.72 | 0.894 |

- Centre sampling costs about 0.6 dB in all, nearly all of it recovered at 2x2. It is not mainly an edge effect:
  from 1 to 4, edges gain +0.49, inside +0.70, outside +0.87.
- The edges' roughly 10 dB deficit against the rest is geometry: where the boundaries are and how finely they
  are cut. More edge resolution and edge position are what can reach it. That means arm 2's placement, and
  moving vertices (move5).
- The scoring protocol stays at pixel centres (Book, 2026-11-24; gsplat is scored the same way), so these 0.6 dB
  are not available.

## Arm 2 on the CPU ball (2026-11-24)

place.py adds two refinement options to fit.py: "place" "error" puts each new point where the score views'
error rays end inside its tet, and "score" "consistent" scores a tet by the median of its per-view error over the
views that see it. Both default off.

The ball: angular stripes, photos at 4x box-averaged, 40 px, 24 train views with 4 held out, 8 test views, log
density, jitter, 150 points refined to about 7k tets, 1440 iterations. 12 seeds, change against sum + Dirichlet on
the same seed, mean +- s.e.:

| variant | train | held-out | test |
|---|---|---|---|
| place error, score sum | -0.28 +- 0.22 | -0.12 +- 0.25 | -0.20 +- 0.24 |
| score consistent alone | -0.45 +- 0.21 | -0.24 +- 0.18 | -0.35 +- 0.21 |
| place error, score consistent | -0.75 +- 0.20 | -0.41 +- 0.15 | -0.67 +- 0.19 |

- **Book's rule:** a variant is clearly worse when its mean change in test is at or under −2 s.e.
  - error placement under the sum score is not clearly worse, so refine-js-logd-place-sum runs on the card
    after move5;
  - with the consistent score it is −3.5 s.e., clearly worse, so no arm runs it.
- **Why the consistent score loses here.** It loses train too, so dropping error that only some views see costs
  fitting. On this ball that error is real structure seen from a few directions, not memorisation.
- **How much weight the ball deserves.** It is fitting-limited (train 29.0, held-out 27.0): a weak gate for lego
  at 6M, which is why place-sum still goes to the card.
- **Edge position.** move5's moving vertices speak first on it, and its result arrives before the arm runs.

## move5's cross-check drift (2026-11-24)

refine-js-logd-move5-lego stopped at 19k: the training renderer was 58.1 dB from tetref at the check view, under
CROSSCHECK_DB 60. It fell steadily (108.2 at 1k, 75.3 at 6k, 68.6 at 10k, 61.0 at 15k), with no non-finite
value, sliver, guard undo or swap revert. Moving vertices are shelved for the reference fit (behind logd at 10k,
3 to 6 times slower, capped near 4.4M tets by memory), so this is a note for the chapter, not a fix.

- **Not stale geometry, not accumulation.** fit.crosscheck syncs first, so tetref and the trainer see the same
  vertices and tets. trainer.render_geom recomputes the planes from the vertex leaf at every render and keeps no
  geometry between steps, so the rebuilds' lag (about 50 iterations) cannot make them stale, and nothing is
  updated incrementally.
- **Not the planes' rounding either.** With moving vertices render_geom computes the planes in float32; the fixed
  path and tetref use tetref.prepare's, computed in float64 and cast. On the CPU ball (7k tets) that rounding is
  the whole of a small gap (fixed 157.5 dB against tetref, render_geom 130.9, the trainer on float64 planes
  157.5, tetref on float32 planes 130.9). On lego it is not: drift_check.py on move5's 10k snapshot (CUDA, view
  r_0, 4.40M tets) gives the trainer 67.90 dB on tetref's own planes, 67.93 on render_geom's, 67.90 on float64
  planes, and repairing the planes of the worst 1e-5 to 1e-2 of tets (by rounding over height, or by sigma times
  rounding) moves none of them by more than 0.03. About 3600 pixels differ by over 1e-3, by 0.033 at most.
- **So it is the CUDA trainer's arithmetic against tetref's on this model**, the same family as fixed-vertex
  logd's dip (lego 77.1 at 8k). Both renderers are float32 on the same planes; they differ in how they find hits
  and compute each segment's entry, exit and length. A likely mechanism (not measured): log density lets sigma
  reach the exp(30) clamp (1.07e13; the
  10k model's sigma q99 is 1.3e7 and tau reaches 4e11), so a grazing segment whose length is a few ulps of float32
  can have any tau from 0 to far past 1 depending on the last bits: a partial-opacity pixel set by rounding.
  The arithmetic itself was not pinned down further (bounded diagnosis).
- **Why move5 falls further than fixed logd.** Moving vertices squeeze tets against the height floors (the guard
  acted on all 19,000 steps, 106M vertex undos): at 10k, 3998 tets are under twice HEIGHT_FLOOR's height
  (4.2e-6) and 47 under H_HARD (1e-6), down to 1.1e-7. Thin tets at the clamp are the grazing segments above,
  and their number grows as the fit goes on; on fixed vertices the mesh's tets keep the shapes refinement gave
  them.
- **Fixed-vertex runs are not near the threshold.** Lowest cross-check per run (CROSSCHECK_DB is 60): logd-lego
  77.1 (8k, during refinement, back to 98 by 40k), logd-ficus 81.8 (25k), logd-drums 91.7, logd-ship 97.8,
  t75 95.8, place-sum 94.4, tau 103.3; every softplus run 109 or more. On fixed vertices the gap falls while
  refinement adds tets (to 9000) and then holds or recovers; it does not drift with training time. None came
  within 10 dB of 60.
- **Size.** 58 dB is an MSE of 1.6e-6, about a quarter of one wholly wrong pixel at 400 px; move5's test MSE at
  10k (29.79 dB) is 1.05e-3. The drift is not why move5 trails logd.

## Arm 2 on lego: error placement (2026-11-24, eval, on 3b3b196)

refine-js-logd-place-sum-lego is logd with "place" "error" (the score stays "sum"). Each new point goes where its
tet's error rays end: every picked tet in stages 1 to 5, and 99.93% in stage 6.

| snapshot | test | held-out | train | logd test |
|---|---|---|---|---|
| 10k | 31.148 | 31.301 | 34.610 | 31.101 |
| 20k | 31.500 | 31.658 | 35.633 | 31.447 |
| 30k | 31.636 | 31.830 | 36.036 | 31.576 |
| 40k | 31.701 | 31.914 | 36.265 | 31.638 |

- **A small, steady gain.** At 40k: test +0.063 (paired over the 200 views, s.e. 0.005, better in 162 of 200),
  held-out +0.067 (s.e. 0.032, 8 of 10), train +0.089. The gain is the same +0.05 to +0.06 at every snapshot.
  This is one seed: the per-view s.e. measures how consistent it is across views, not run-to-run noise. On the
  same views, tau against logd is +0.127 and t75 is −0.024.
- **Where it lands (errsplit at 40k).**
  - Edges: error share 0.887 against 0.889, PSNR 24.68 against 24.62 (+0.06).
  - Inside: 31.06 against 31.03.
  - Outside: 52.08 against 52.64, at 0.5% of the error.
  - Placing points on the error rays moves the edges no more than the whole image: the edges' error is not for
    want of points in the right place inside their tets.
- **Cost.** Re-meshing is 25 to 50% slower (37 against 25 s at stage 1, 76 against 60 at stage 6), about 100 s on
  a 6900 s fit. Size and memory are the same: 6.00M tets, 6562 MiB reserved.
- **Reading.** It is a real but small gain: 0.06 of the 3.0 dB lego still needs to reach 34.70. Where the points go
  inside a tet is not the lever, so the redistribution follow-up planned "if place-sum gains" is not worth an arm.
  Error placement can stay as a free extra on whatever base comes next.
