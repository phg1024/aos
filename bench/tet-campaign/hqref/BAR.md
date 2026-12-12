# What the 1 dB bar would take: design note (no code)

Book's ask (2026-11-20), after decision 20: test PSNR within 1 dB of gsplat's p1 row at 400 px (lego >= 34.70,
ficus >= 32.23, ship >= 30.58, drums >= 25.78), train photos only, still a tet mesh (decision 14). We are 7.3 dB
short on lego (refine, 28.44 at 12k) and 4.5 dB short on ship. This note covers what that needs beyond the
queued arms (holdout, TV x2, SH1 rate, vertex colour, refine-cuda, refine-move), ranked by expected gain per
card-hour.

## What the data says first

The shortfall is mostly a train-test gap, not missing capacity. refine-lego reached 39.9 dB on train views
while test stayed at 28.4 from 12k on. Stages 5 and 6 and the last 8k iterations raised train only, and
fixed-200k gained 0.03 dB from 15k to 20k. So three of the four asked-about levers add capacity or time to a
model that already memorises. **On today's recipe, none of them should move test.** Each is ranked by what it
could give after the gap closes.

Two measurements decide the order below, and both are nearly free:
- **gsplat's own train PSNR** (eval has it queued before calib-2). If gsplat's gap is 2 to 3 dB, ours (11.5 dB
  on lego) is the problem to solve. If gsplat's is also large, capacity matters more than this note assumes.
- **Where refine-lego's test error is.** Split the error of the saved test renders three ways: outside the
  object's mask, near image edges (a dilated gradient mask of the photo), and flat inside. These are
  renders and photos the study already scores, so no card time and nothing enters reference/. Error outside
  the mask means floaters (levers 2 and 3). Error at edges means geometry (moving vertices, lever 1). Error
  in flat regions means colour that memorises (TV, vertex colour, SH).

## Ranked

| # | lever | work | card time | expected on lego | source |
|---|---|---|---|---|---|
| 1 | Sub-pixel ray jitter in training | half a day | one CUDA arm, about 1.7 h | 0.5 to 2 dB, a guess | ours, from the diagnosis |
| 2 | Alpha-aware training: random background | hours | one arm | 0.3 to 1 dB, a guess | Instant-NGP's practice on Blender |
| 3 | Surface concentration (distortion loss) | 1 day | one arm | 0.3 to 1 dB, a guess | Mip-NeRF 360 |
| 4 | Radiance Meshes' densification: per-tet SSIM and variance scores, new vertex where the two worst rays meet | 1 day | one arm | 0.3 to 1 dB | Radiance Meshes |
| 5 | Positional-gradient densification (gradient x cell radius) | hours, after step 3 | one arm | small to moderate | Radiant Foam |
| 6 | Longer fits, up to about 10 h | none | 5 to 10 h an arm | about 0 now | our curves |
| 7 | SH degree 2 or 3, with a warm-up | 2 to 3 days, trusted code | one arm, more VRAM | 0.2 to 0.5 on lego, more on ship | Radiant Foam, 3DGS |
| 8 | Mesh above 6M on the CUDA trainer | 1 to 2 days (hit memory) | 3 h or more an arm | about 0 now | our curves |
| 9 | A training-time field baked to per-tet values | 2 to 4 days | 3 h or more an arm | possibly large | Radiance Meshes |

### 1. Sub-pixel ray jitter

tetref, the trainer and the photos all use one ray per pixel, through its centre. Each train view is the
same 160k rays every iteration, and a small tet near the surface is crossed by a handful of them. It can be
painted to match exactly those rays, and nothing constrains it between them. A test view's rays fall in the
gaps. Blender's photos are antialiased, so a pixel's value is the area average, not the point value.

Draw each pixel's ray at a uniform random point inside the pixel each iteration. The model then has to match
the photo everywhere inside the pixel, which is what a novel view samples. Scoring stays at pixel centres,
so tetref renders the result exactly and nothing in the artifact changes. The trainer already takes per-pixel
directions; the change is the camera rays and a one-pixel margin on the screen boxes. There is no extra
render cost. It is first because it attacks the memorisation directly, at almost no card time. The expected
gain is a guess with no measurement behind it. A CPU toy on the ball would check the sign in an hour.

### 2. Random background from the train photos' alpha

The train photos carry alpha, and the visual hull already uses the masks. On a fixed white background the
model is free to explain white pixels as white density in front of the background, and test views see that
fog from the side. Compositing the train photo over a random colour each iteration (and rendering with the
same colour) makes empty space have to be empty. Evaluation stays on white. This is Book's call under "train
photos only": it uses no new data, only the alpha channel of the same photos. The outside-hull counts from
refinement and the mask split above say how much fog there is.

### 3. A distortion loss

Mip-NeRF 360's distortion loss pulls each ray's weight toward one short interval, so density settles on
surfaces instead of thin layers. Per segment it needs the ray's running weight sums, which the backward
already walks. The CUDA backward gets a second term, checked against tetref under autograd, as calib-2 checks
the image term. A day with its check, then one arm with two weights.

### 4. Radiance Meshes' densification

Our score is the probe's error mass plus the density demand, and new points go at random (Dirichlet(2))
in the chosen tets. Radiance Meshes scores tets by per-tet SSIM and variance error and puts the new vertex
where the two worst rays through the tet pass closest, or at random. Putting the vertex on the error,
instead of anywhere in the tet, should buy the same detail with fewer tets, so fewer free parameters. It
reuses refine.py's selection and transfer. One arm.

### 5. Radiant Foam's positional gradient

Once vertices move, the vertex gradient is free. Radiant Foam densifies where the gradient times the cell
radius is high, the analogue of 3DGS's positional gradient. It is an extra score term (or a replacement),
hours of work after step 3. It depends on refine-move working, so it is behind 1 to 4.

### 6. Longer fits

Our curves are flat from 12k (refine) and from 15k (fixed-200k). A 10 h fit buys nothing on today's recipe.
It is only for an arm whose held-out PSNR is still rising at 20k; refine-holdout's held-out curve shows that.
A 10 h arm fits the 09:10 to 06:00 window once a day, so it costs a whole night of the card.

### 7. SH degree 2 or 3

- **Gain.** Lego is mostly diffuse; ship's water and drums' metal are not. 3DGS's own ablation loses a few
  tenths of a dB without SH on its scenes. Radiant Foam uses degree 3 with the higher orders warmed up over the
  first quarter. Per tet it is 27 (degree 2) or 48 (degree 3) colour numbers instead of 12, so it adds
  exactly the per-tet freedom that memorises. It goes after the gap closes, and per scene.
- **VRAM.** Each extra float costs about 16 bytes per tet (value, gradient, two Adam moments). At 6M tets degree 2
  costs about 1.4 GB more and degree 3 about 3.5 GB, so degree 3 roughly halves the tets that fit under 8000 MiB.
- **Work.** tetref, spec.py, the artifact format and start2 all assume degree 1. This is a change to trusted
  code and to the Part 2 model format, like corner colour. It needs tetref and the trainer changed together,
  then calib again.

### 8. A mesh above 6M

At fixed vertices, stages 5 and 6 (to 5.75M tets) raised train only. More tets is more free parameters where
the views are fewest. It is worth reconsidering only if, after moving vertices and levers 1 to 3, held-out
PSNR still rises at the cap. Then it needs the hit buffer split across passes (12 bytes a hit), and s/it
grows with the hits. Radiance Meshes reaches 4 to 9M tets and 2.5 to 4.5 GPU-hours on a high-end GPU, so on the campaign GPU
Ti that regime is the 10 h fit of lever 6.

### 9. A field baked to per-tet values

As GENERALISE.md lever 6. It is still last, but it is the one lever that shares parameters across
neighbouring tets by construction, which is the coupling the diagnosis says is missing. If 1 to 3 and moving
vertices leave lego more than about 3 dB short, it is the route the published near-3DGS tet method takes,
and the decision to train that way is Book's and the user's.

## The risk to say now

I know of no tet-mesh or Delaunay result on NeRF Synthetic at 400 px within 1 dB of 3DGS. The published
near-3DGS numbers (Radiant Foam, Radiance Meshes) are on Mip-NeRF 360, with millions of cells and moving
vertices. Tetra-NeRF averages 32.5 dB on Blender with an MLP decoder. The bar may not be reachable on the campaign GPU
Ti inside about 10 h without the field (lever 9). I propose a checkpoint after refine-move and the next two
levers: if lego is still more than 3 dB short, it goes to Book and the user, with the field as the option.

## Ball checks (2026-11-20)

Book's go (2026-11-20) took levers 1 and 2 to a CPU sign check before any arm. The ball is test_hqref's, with
angular stripes added, its photos rendered at 4x and box-averaged as Blender's are (photos sampled at pixel
centres would have favoured centre rays). 40 px, 24 train views with r_3, r_9, r_15, r_21 held out, 8 test views,
refine on the torch trainer from 150 points, re-meshed every 120 iterations to 720 (about 16k tets), 1440
iterations. Four seeds, each lever against refine on the same seed (same views, order and start):

| lever | train | held-out | test | per seed, test |
|---|---|---|---|---|
| refine (absolute) | 40.96 | 26.68 | 29.93 | |
| jitter | -7.44 | +1.31 | +1.19 | +1.04, +1.19, +1.20, +1.32 |
| random background | -7.57 | -0.21 | -1.22 | -1.14, -0.29, -1.73, -1.73 |

The ball reaches lego's regime here: a 14 dB train-test gap (40.96 / 26.68). Jitter trades 7.4 dB of train for
1.2 to 1.3 dB of held-out and test, on every seed: the memorisation the diagnosis named. A shorter run first
(480 iterations, 6k tets, 2 seeds, a 2.4 dB gap) showed nothing either way (refine's seeds 0.85 dB apart). The
random background lost on the ball. The ball has no fog to remove, so this does not rule it out on lego, where
errsplit's outside-mask share would argue for it; it has no arm until then. refine-cuda-jitter is the arm.

## Ship's memory (2026-11-21)

refine-cuda-jitter-40k-ship was budget-held from its second re-mesh at 3.50M tets (27.70 test), lego's at 6.0M. Its
allocated memory grew about 970 bytes a tet against lego's 610, about the per-tet floor of params, Adam and the
prepared mesh. The trainer keeps every band's hits (12 bytes each) until the backward, so the image's hits are held
at once, and rays cross every tet inside the hull whatever its opacity. fit.json's per-stage hits (187621f) confirm
it: about 33M hits a render on ship at 3.8M tets, against lego's 25M at 6M tets, and reserved memory growing about
900 MiB per million tets on ship. A backward that recomputes each band's hits would cut the peak to one band's.

It was not worth building: refine-jit-ship-b7200 (the refine budget at 7200 MiB) bought 9% more tets and +0.03 dB.
Ship is not tet-limited at this scale, so the recompute is parked (Book, 2026-11-21).
