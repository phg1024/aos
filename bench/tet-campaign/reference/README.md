# The tet renderer interface

A candidate is a renderer and nothing else. The training loop (`tetloop.py`), the recipe, the
mesh and the data are fixed; `tetref/` is the reference that a candidate must match and beat.

## The package

```
tetcand/__init__.py        required: prepare() and render(), below
tetcand/**/*.py            optional: more of the package
csrc/<name>/**/*.cpp|.cc|.cu   optional, at most 4 names: each directory builds one extension module
csrc/**/*.h|.cuh|.hpp      headers; csrc/ is on the include path
**/*.md, **/*.txt          notes
```

- `<name>` is `tetcand_` followed by up to 24 lowercase letters, digits or underscores. The
  module is imported by that name (`import tetcand_kernels`); bind it with
  `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` and put autograd in a `torch.autograd.Function` in
  `tetcand`.
- `build.py` builds the extensions with fixed flags: C++ `-O3 -std=c++17`, CUDA
  `-O3 -std=c++17 -lineinfo`, for sm_75 only, without `--use_fast_math` (intrinsics such as
  `__expf` remain available). There is no setup.py and no flag of the candidate's own, and nothing
  compiles at run time.
- Nothing else: no prebuilt files or data, no symbolic links, at most 2,000 files and 2 MB, and no
  single string, bytes or number-list literal over 64 KB (purity.py): a renderer embeds no model.
  `purity.py` says what the source may use.

## prepare(vertices, tets, neighbors=None, device=None) -> mesh

Called once per fit, inside the timed span. `vertices` [V, 3] float32, `tets` [T, 4] int64 (each
tet positively oriented), `neighbors` [T, 4] int64 (the tet across face i, opposite vertex i, or
-1), all tensors on `device`. The returned object is passed back to `render` unchanged; it may hold
anything that depends only on the mesh.

## render(mesh, params, camera) -> image

- `params = {"density": [T], "sh": [T, 4, 3]}`, float32 tensors that require grad: the raw density
  (sigma = softplus(density)) and degree-1 spherical harmonics per tet. Only this layout, "tet";
  the reference's "corner" and "vertex" layouts are not part of the interface.
- `camera = {"w2c": [4, 4] OpenCV world-to-camera, "K": [3, 3], "width": W, "height": H}`
  (numpy arrays and ints). render() must honour any width, height and K: the fits use 400 x 400
  and a centred principal point, but renderdiff also renders non-square frames, an off-centre
  principal point and other angles of view.
- Every mesh vertex is in front of the camera: the reference refuses a camera with a vertex at
  depth <= 0, so a candidate need not handle one and no check asks for one. Near-plane handling
  means vertices at small positive depths, which renderdiff's near poses reach.
- Returns `[H, W, 3]` float32 on the mesh's device, differentiable in `params`, as
  `tetref/spec.py` defines the image: rays through pixel centres, exact constant-density segments
  in each tet, front-to-back compositing, white background.
- It may cache anything that depends only on the mesh and the camera.
- It must not change `params` (they are the fit's own tensors): tetloop reads their version counters
  before each render and checks them after it and after the backward pass, and refuses a fit where
  they moved or where the image shares their storage.

## Early termination

Not allowed (the user's decision, 2026-11-13). The reference composites every segment of every ray,
and a candidate must match it within the frozen tolerances. Stopping a ray once its transmittance
is small, as 3DGS does, zeroes the gradients of the tets behind; gradcheck refuses it at 1e-4 and
1e-3 in every class, and its calibration keeps both thresholds as probes, never as tolerances.
Skipping work that contributes nothing, such as segments after the transmittance is exactly 0 in
float32, is a candidate's own business: the tolerances decide.

## Known limits

A ray that lies exactly in a face's plane is on the boundary between the face's two tets, and which
of them owns it is decided by rounding. In float32 the reference may split such a segment between
the two tets, give all of it to one, count it in both, or drop it. Such rays have measure zero in
real renders. gradcheck judges its vertex and face cases in a degenerate tolerance class of their
own, which absorbs this, and a candidate may use any consistent rule for these ties. On a tie the
per-tet split of the gradients is ill-posed even where the image is well-posed (the two tets of
gradcheck's face case have equal parameters), which is why that class judges gradients by
bad_fraction alone.

## How it is judged

`gradcheck.py` and `renderdiff.py` compare images and gradients with `tetref` in float64, on small
meshes and on the real lego mesh, within the tolerances frozen in `freeze.json`. gradcheck draws its
cases fresh each time (parameters, cameras, a random linear loss) and renders each camera twice with
different parameters in one process, so nothing may be cached across a change of `params`.
renderdiff judges `render` under `torch.no_grad`, the path the render-speed measurement times, from
fresh poses near and far, with a model like a fit's.
`gatefit.py` fits lego and a second scene with `tetloop.py` and scores the result with `tetref`.
Speed is the wall time of a whole fit, timed by `bench.py` and the gate. Peak GPU memory must stay
under 8,000 MiB. Every check runs the candidate in a confined child process (`landlock.py`).
