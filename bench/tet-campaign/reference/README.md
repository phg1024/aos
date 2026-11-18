# The tet renderer interface

A candidate is a renderer of a fixed fitted model and nothing else (decision 12). The model is a
tetrahedral mesh with a density and degree-1 spherical-harmonics colour per tet, fitted once by the
reference; the candidate renders it faster. `tetref/` is the reference renderer whose images a
candidate must stay close to, and `start/` is it packaged as a candidate (round 1 starts there).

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

Called once per scene, in a confined child of its own (`preparechild.py`), timed by the parent and
capped at 60 s (`freeze.json` "prepare_seconds"), outside the frame time and reported. `model` holds
torch tensors on the card: `vertices` [V, 3] float32, `tets` [T, 4] int64 (each tet positively
oriented), `neighbors` [T, 4] int64 (the tet across face i, opposite vertex i, or -1), `density`
[T] float32 (raw: sigma = softplus(density)) and `sh` [T, 4, 3] float32.

The artifact must stay a tetrahedral mesh (decision 14). It is a dict of tensors (or numpy arrays):
- `vertices`, `tets`, `neighbors`: the mesh, which in this campaign must be the reference's own;
- any other key: per-tet parameters, floats with T rows, at most 16 values a tet in all (the
  reference's density and SH are 13), for example density and SH in another precision or order;
- `aux`: a dict of auxiliary arrays (an acceleration structure: tile lists, a BVH, an order), numeric,
  no more bytes in all than the mesh's three arrays.
`artifact.py` checks it after prepare, outside the candidate's process, and the gate refuses an
artifact that is not this. The rule beneath the check: render composites along rays through the
artifact's tets. No part may convert the scene to another representation (Gaussians, a voxel grid,
a NeRF or MLP, baked images, textures or light fields), whatever fits under the cap; the verifier
confirms how render uses the artifact, and every accepted candidate's code is reviewed.

## load(artifact) -> state

Called once per scene in the render child's setup (`renderchild.py`), outside the frame time:
`artifact` is what prepare returned, saved and read back, as tensors on the card (`aux` a dict of
them). It must not change those tensors.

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
  pixel centres, constant-density segments in each tet, front-to-back compositing, white background.
- Nothing may be cached across frames that depends on the camera: poses are drawn fresh at every
  evaluation.

## Approximations

Any approximation is allowed as long as the images stay close to the reference's (`renderqual.py`):
per scene, the mean PSNR over the poses at least 40 dB and the worst view at least 35 dB, against
`tetref` in float32 on the same model and poses. Early ray termination is allowed (the user's decision
12, which reverses the fit campaign's rule); lower precision, culling and reordering are the
candidate's business. The bar decides.

## Known limits

A ray that lies exactly in a face's plane, or passes through an edge, is on a boundary, and which tet
owns it is decided by rounding; the reference in float32 may differ from itself in float64 there.
Such rays have measure zero in real renders, and the PSNR bar absorbs them.

## How it is judged

`renderqual.py` (the gate) and `bench.py` (the speed) both run on four scenes: lego, whose mesh and
model the agents see, and three no agent sees. renderqual draws its poses fresh each time, runs the
candidate's prepare, checks the artifact, renders every pose with the candidate and with `tetref`, and
judges each scene by PSNR. In the same child as the fresh poses, the candidate also renders a fixed
set of poses (the same in every round) before them and again after them, and each repeated pair must
match to `REPEAT["floor"]`: an image that depends on scheduling or on what was rendered before fails,
whatever the fresh poses show (tet-4 round 7). The fixed poses are public (their seed is in
`renderqual.py`, which agents can read), so the check guards against accidents, such as scheduling or
state carried between frames, not against an adversary: a renderer that caches images by camera passes
it, and state carried across poses on purpose is left to Book's review of each diff. `repeatdiag.py`
records those pairs without judging them, to set the floor and the set. `guardcal.py` measures honest changed models for Part 2's fresh-pose guard, which compares a model's images against `tetref`'s on the test cameras and on fresh poses: the reference with its shortest edges collapsed (`simplify.py`), plain and fitted to `tetref`'s renders for a few minutes (`distillchild.py`), to set the guard's margin and its per-view cap; none of the three is a gate check. bench times the frames over a pipe, per scene, against the reference's
frozen frame times, spot-checks two timed frames against `tetref`, and reports each scene's speedup
and their geometric mean, the campaign's headline. Peak GPU memory must stay under 8,000 MiB. Every
child that runs candidate code is confined (`landlock.py`): it reads only what it is given, writes
only its own directory, has no network, and sees no other process.
