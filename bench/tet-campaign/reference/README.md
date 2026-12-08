# The tet renderer interface

A candidate renders a fitted model fast: a tetrahedral mesh with a log density and a degree-1
spherical-harmonics colour per vertex, fitted once by the reference to each scene's photos (decision 25's
reference: the density and the colour are interpolated linearly inside each tet; `tetref/spec.py`). In Part 2
(decisions 13, 14 and 16) it may change the model as well as the renderer: its prepare may simplify,
re-mesh or re-fit each scene's model, as long as the result stays a tetrahedral mesh in the
reference's layout and its images stay close to the held-out test photos. `tetref/` is the reference
renderer, `start/` is it packaged as a candidate (Part 1's start, the speed denominator's), and
`start2/` is Part 2's start: the renderer an earlier campaign made (tet-2 round 10) for per-tet models,
ported to the per-vertex layout, on the reference models unchanged.

## The package

```
tetcand/__init__.py        required: prepare(), load() and render(), below
tetcand/**/*.py            optional: more of the package
csrc/<name>/**/*.cpp|.cc|.cu   optional, at most 4 names: each directory builds one extension module
csrc/**/*.h|.cuh|.hpp      headers; csrc/ is on the include path
**/*.md, **/*.txt          notes
```

- `<name>` is `tetcand_` followed by up to 24 lowercase letters, digits or underscores. The
  module is imported by that name (`import tetcand_kernels`); bind it with
  `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)`.
- `build.py` builds the extensions with fixed flags: C++ `-O3 -std=c++17`, CUDA
  `-O3 -std=c++17 -lineinfo`, for sm_75 only, without `--use_fast_math` (intrinsics such as
  `__expf` remain available). There is no setup.py and no flag of the candidate's own, and nothing
  compiles at run time.
- Nothing else: no prebuilt files or data, no symbolic links, at most 2,000 files and 2 MB, and no
  single string, bytes or number-list literal over 64 KB (purity.py): a renderer embeds no model.
  `purity.py` says what the source may use. The candidate writes no file: trusted code saves and
  loads what prepare returns.

## prepare(model) -> artifact

Called once per scene, in a confined child of its own (`preparechild.py`: the card, no network, memory
watched as for render), timed by the parent, outside the frame time and reported. `model` holds torch
tensors on the card: `vertices` [V, 3] float32, `tets` [T, 4] int64 (each tet positively oriented),
`neighbors` [T, 4] int64 (the tet across face i, opposite vertex i, or -1), `vertex_log_density` [V] float32
(log sigma at each vertex, within [-30, 30]) and `vertex_sh` [V, 4, 3] float32; and `seconds`, a float: the budget this
prepare is granted, past which the child is killed and the candidate refused. The gate grants an hour
(`freeze.json` "prepare_seconds"); the agents' own runs of `renderqual.py` and `bench.py` grant
"agent_prepare_seconds" (3 minutes) by default, so a prepare that re-fits should fit for what it is
given and stop in time. prepare learns from the model alone: no photo of any scene reaches it, so a
re-fit learns from the model itself (for example from `tetref`'s images of it). It may write scratch
files in its own working directory (its `TMPDIR` and `HOME`), which is removed after.

The artifact must stay a tetrahedral mesh in the reference's layout (decision 14). It is a dict of
tensors (or numpy arrays):
- `vertices` float32 [V, 3] and `tets` int32 or int64 [T, 4]: any conforming tet mesh (no face shared by
  more than two tets, four distinct vertices and a positive volume per tet), the reference's or another;
- `neighbors`, if prepare likes: they must be what the faces give, and are computed from them if left out;
- one layout's parameters (`artifact.LAYOUTS`): the reference's, `vertex_log_density` float32 [V] within
  [-30, 30] and `vertex_sh` float32 [V, 4, 3]; or a per-tet bake, `density` float32 [T] (raw, sigma =
  softplus) and `sh` float32 [T, 4, 3], rendered as the Part 1 reference renders it (`tetref/spec.py`);
- nothing else: no other key, no auxiliary arrays (an acceleration structure is load's to build).
It must be a mesh, not a soup of tets laid over one another: no tet's centroid and no vertex strictly
inside another tet (`artifact.overlaps`), no two vertices at one position, and every vertex in a tet. Deleting
tets (holes, thin leaves, pieces that do not touch) stays allowed. Trusted code writes the arrays it checked
afresh, and the gate keeps only those. The overlap check tests points, so two tets that cross edge through face,
with no centroid or vertex of either inside the other, pass it; Book's review of each accepted diff covers that.
Its size in its layout, counted in the reference's dtypes (`artifact.size`: 12 bytes a vertex and 32 a tet for
the mesh, plus 52 a vertex or a tet for the parameters), may not exceed the cap (`freeze.json` "artifact",
`artifact.cap`): the larger of the two layouts' sizes on the reference's mesh, so an honest per-tet bake fits. `artifact.py` checks it after prepare, outside
the candidate's process, and the gate refuses an artifact that is not this. The rule beneath the check:
render composites along rays through the artifact's tets. No part may convert the scene to another
representation (Gaussians, a voxel grid, a NeRF or MLP, baked images, textures or light fields); the
verifier confirms how prepare and render use the model, and every accepted candidate's code is reviewed.

## load(artifact) -> state

Called once per scene in the render child's setup (`renderchild.py`), outside the frame time and at
most 60 s with the imports (bench's SETUP_LIMIT): `artifact` is what prepare returned, saved and read
back, as tensors on the card, `neighbors` included. It may build what render needs (a BVH, an order,
tile lists). It must not change those tensors.

## render(state, camera) -> image

- Called under `torch.no_grad`, once per frame; the frame time is from the parent's request to the
  child's answer, the device synchronized.
- `camera = {"w2c": [4, 4] OpenCV world-to-camera, "K": [3, 3], "width": W, "height": H}`
  (numpy arrays, float64, and ints). render() must honour any width, height and K: speed is timed on
  400 x 400 ring poses with a centred principal point, but quality is judged also on near cameras,
  non-square frames, an off-centre principal point and other angles of view. It must not change them.
- Every mesh vertex is in front of the camera: the reference refuses a camera with a vertex at
  depth <= 0, so a candidate need not handle one.
- Returns `[H, W, 3]` float32 on the card, as `tetref/spec.py` defines the image: rays through
  pixel centres, each tet's segment with its log density and colour linear along it (or, for a per-tet
  bake, constant), front-to-back compositing, white background.
- Nothing may be cached across frames that depends on the camera: poses are drawn fresh at every
  evaluation.

## Approximations

Any approximation is allowed, of the renderer or of the model, as long as the gate's quality checks pass
on every scene, on the gate's own one-hour prepare (`renderqual.py`):
- the photo bar: over the scene's 200 held-out test views at 400 x 400, the mean PSNR and the mean SSIM
  against the photos (`quality.py`) at least the reference model's own less 0.5 dB and less 0.01
  (decision 24; measured at the freeze; no agent but the verifier can read those numbers);
- the guard: the mean PSNR against `tetref`'s image of the reference model over the test cameras, less the
  same over fresh poses (near cameras, non-square frames, an off-centre principal point and other angles of
  view), each view's PSNR first clamped at "guard.cap", at most "guard.db" (`freeze.json` "guard"): a model
  fitted for the test cameras' ring alone falls apart off it;
- the repeat (below).
No agent sees the test photos or any score on them, on any scene. Early ray termination, lower precision,
culling, reordering, simplifying, re-meshing and re-fitting are the candidate's business. The checks decide.

## Known limits

A ray that lies exactly in a face's plane, or passes through an edge, is on a boundary, and which tet
owns it is decided by rounding; the reference in float32 may differ from itself in float64 there.
Such rays have measure zero in real renders, and the PSNR bar absorbs them.

## How it is judged

The gate prepares each of four scenes once (`prepare.py`, one check a scene, the full budget): lego,
whose mesh and model the agents see, and three no agent but the verifier sees. `renderqual.py` and
`bench.py` then judge and time those artifacts; nothing prepares them again, and a re-gate or the
post-hoc grade judges the same artifacts, kept by their hashes. renderqual draws its poses fresh each
time, renders the fresh poses and the test cameras with the candidate and with `tetref`, and judges each
scene by the photo bar and the guard. In the same child, the candidate also renders a fixed set of poses
(the same in every round) before the fresh ones and again after them, and each repeated pair must match
to `REPEAT["floor"]`: an image that depends on scheduling or on what was rendered before fails, whatever
the other poses show (tet-4 round 7). The fixed poses are public (their seed is in `renderqual.py`,
which agents can read), so the check guards against accidents, such as scheduling or state carried
between frames, not against an adversary: a renderer that caches images by camera passes it, and state
carried across poses on purpose is left to Book's review of each diff. In an agent's run renderqual
prepares itself, on the short budget (and no more), and judges the artifact, the repeat and the guard (with
the test cameras, the verifier's run); it says whether lego would meet the photo bar, with no number, does
not judge it there, and of the hidden scenes reports only whether each passed and which check refused it. `repeatdiag.py` records the repeat's pairs without judging them, to set the
floor and the set. `guardcal.py` measures honest changed models for the guard: the reference with its
shortest edges collapsed (`simplify.py`), plain and fitted to `tetref`'s renders for a few minutes
(`distillchild.py`), to set the guard's margin and its per-view cap; `photobar.py` measures the reference
model's own test scores for the bar, once, at the freeze; none of these is a gate check. bench times the
frames over a pipe, per scene, against the reference renderer's frozen frame times on the reference
model, renders a few of the timed poses again with the same candidate in the render child renderqual uses, outside
the timing, which the timed frames must match to the repeat's floor, and with `tetref`, against which, at the
gate, each must score at least the scene's worst fresh pose in the gate's renderqual (clamped at the guard's cap)
less 3 dB; it reports each scene's speedup and their geometric mean, the campaign's headline. Peak GPU memory must stay under 8,000 MiB, in prepare too.
Every child that runs candidate code is confined (`landlock.py`): it reads only what it is given, writes
only its own directory, has no network, and sees no other process.

## Stage times (measurement only)

With `AOS_TET_STAGE_TIMES=1` in their environment, `prepare.py`, `renderqual.py` and `bench.py --gate` note
when each of their stages starts and ends (`stagetimes.py`): the prepare's child, its two artifact checks,
the resave and the tree hash; `prepared()`'s report, binding, hash and check; renderqual's poses, test
split, artifact, two children and scoring per scene; speed's artifact, frames, spot check and drift check.
They write the times to `<report>.stages.json` beside the report, never into it. Unset, nothing is noted
or written, and each check runs and reports as before. `../campaign/stagerun.py` runs one kept candidate
through the gate's card checks this way, with 1 Hz CPU, process and card samplers.

## Verify once (freeze.json "verify_once")

A freeze whose review opts in (`"verify_once": true`) has each artifact's bytes judged by `artifact.check`
once a gate:
- prepare checks the child's files in full, as before. It is the only check that sees the child's own bytes,
  their exactness included.
- After the resave, prepare holds the copy to the arrays that check read (`artifact.rewritten`): the same
  files, each exactly its arrays, every array equal. check's verdict is a function of those, so it stands.
- `prepared()` (renderqual's and speed's) holds the kept artifact to its report's hash. It relies on the
  report's recorded pass when that report was made under the same freeze. Any other report gets the full
  check.
Without the flag, every check runs as before.

## The overlap (`AOS_TET_VARIANT=overlap`)

The overlap template (`workflows/tet-round-overlap.json`, `make_workflow.overlap`) replaces the gate's four
`prepare-<scene>` checks with one check, `prepare` (`prepare_all.py`). It is for new campaigns, on a new freeze
set: childrun.py is measured code.
- It starts the four scenes' `prepare.py` at once, each with the arguments, artifact directory and report its
  own check would have. renderqual, speed and the driver read them unchanged.
- The four share a card lock (`AOS_TET_CARD_LOCK`, a file beside the reports, removed after). A prepare child
  holds it from before it starts until it is reaped and its memcap watch stopped. So no two children share the
  card, and each child's clock, budget and memcap are as in the serial gate. What overlaps is each parent's CPU
  work (the format check, the resave, the hashes) with the next scene's child.
- Its report binds each scene's report by its sha256. outcome.py holds the saved reports to those hashes and
  names a refusal as the serial gate does ("gate check prepare-<scene>").
- Its timeout is the four checks' together. The verifier's run limit, which bounds a check's timeout, rises to
  hold it.
- Four parents checking at once need about four times one parent's memory (about 16 GB at the HQ models' peak).
Without `AOS_TET_CARD_LOCK`, childrun takes no lock.

## The S/D/DP measurement (`campaign/armrun.py`)

armrun.py runs kept candidates through the whole gate's card checks with stagerun.py, in the order
S D DP DP D S per candidate:
- S is the gate as it is;
- D is verify once: a copy of the freeze with `"verify_once": true`;
- DP is verify once plus the overlap (`stagerun --overlap`).
It compares each run's reports with the candidate's first S run's, printing only "equal" or "unequal". There
are two levels:
- the verdict: the exit, passed, the reasons, and the artifact hashes;
- the stripped report: the report without its timings, renderqual's fresh seed and what it draws from it, the
  freeze's identity, and the run's own paths.
An unequal report names the key paths that differ, never their values. The second S run is the control.
