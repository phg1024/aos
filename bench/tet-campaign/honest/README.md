# The honest candidate

A CUDA renderer for the "tet" layout, written for correctness and readability only (decision 11).
It goes through the gate as any candidate does, and its bench speedup is recorded as measured: in the
render campaign (decision 12), its forward path is the "correct, untuned" baseline. Nobody iterates on
its speed. It stays outside every AOS mount.

In Part 2 (decision 25's per-vertex reference), honest stays per-tet: it renders the "tet" layout only and is not
ported, so it is not recorded on the new reference. Its record is Part 1's, on Part 1's per-tet models.

- `tetcand/__init__.py`: the render campaign's interface, prepare(model) (the model unchanged),
  load(artifact) and render(state, camera); beneath them prepare_mesh() and render_params(), the fit
  campaign's differentiable render. Per render, sigma and the per-tet RGB come from PyTorch ops, so
  autograd carries the gradients through softplus and the SH. The hull's tets are binned into 16 x 16
  tiles, and a `torch.autograd.Function` calls the kernels.
- `csrc/tetcand_cuda/render.cu`: one block per tile and one thread per pixel. A thread comes in at
  the boundary face (one with no neighbour) of a listed tet that its ray crosses first, found from the
  face's vertices. Then it walks the mesh through `neighbors` across the face the ray leaves by: the
  face it reaches first, the lowest-numbered on a tie, never the face it came in by.
  - Each segment runs from where the last one ended to the tet's exit face, so the segments cover
    the ray without gaps.
  - Where the ray leaves by a boundary face, the walk comes in again at the next boundary face the ray
    crosses, if there is one. A mesh from tetmesh has the cube for its hull, but the walk does not
    need a convex hull.
  - The geometry is in double: the face planes, where the ray is, and the entry. The rays are the
    reference's, in float32.
  - The backward pass replays the walk front to back in double: the light behind a segment is the
    pixel's colour less the light up to it.
  - A walk that takes more steps than there are tets, has no face to leave by, or ends in front of a
    listed tet that the ray meets ("missed") is counted. The render raises `WalkFault` rather than
    return a truncated image.

## Why the entry is a face, and the geometry double (pa-r1)

The hull tets on the cube's faces are slivers: three of the cube's corners and a point very close to
the face. Near their rims they are thinner than float32 can resolve from a plane. preflight A's run
pa-r1 found the honest image wrong on ring and frame poses, down to 15 dB, and eval's diagnosis traced
every bad pixel to the walk's start:
- the old start took the listed tet with the smallest entry among those its float32 planes gave a
  segment;
- the sliver the ray really enters by had no length in float32;
- so the start was a sliver on the cube's far face, which the ray only clips on its way out;
- the walk went about 1e-4 there, left the mesh and ended, missing every tet in between.

The entry is now the boundary face the ray crosses into the mesh first, a ray-triangle test on the
face's vertices in double that does not depend on how thin the tet behind it is. A float32 walk that
did come in by the right sliver could still leave it by the wrong face, so the planes are double too.

## Why a walk and not a depth sort

Sorting a tile's tets by power distance from the camera is a visibility order for a Delaunay mesh,
but it is not a total order where tets are cospherical. Every tetmesh mesh has such tets, because the
cube's four corners on each face are cocircular. The two tets on a face's diagonal share one
circumsphere, and that order failed for strips of pixels. The walk needs only a conforming mesh and a
camera outside it, which the interface promises.

A ray in a face's plane is a tie (the reference's README, Known limits). There the walk may split
the face's chord between its two tets, but it neither drops nor doubles any of it.

## Cost

On a 1.35M-tet mesh at 400 px, the hull has 12 tets, so each tile's list averages about 5. A walk
averages about 215 steps, so a frame is about 35M steps forward and as many backward. The only
per-pixel state between the passes is the colour in double (3.8 MB at 400 x 400). Nothing is stored
per segment. The planes in double take about 170 MB for such a mesh. The walk's arithmetic is in
double, which a consumer card runs far slower than float32, so honest is slower than it was; its speed
is recorded as measured, not tuned.

## Tests

`tests/test_honest.py` checks the method in numpy on the Mac:
- the walk against brute-force intersection;
- the kernels' walk (double planes, float32 rays) on gradcheck's vertex and face cases, and on rays
  aimed at vertices, edge midpoints and face planes;
- an entry through a sliver float32 cannot see (pa-r1), and rays that leave a mesh and come in again
  (two boxes, and a U);
- that the faults raise;
- the image against spec.oracle_render;
- the backward against finite differences;
- render.cu's device code itself, compiled for the CPU and run over every tile and thread, against the
  model: the same image to 1e-12, with no fault.

`tests/honest_smoke.py` times training steps on the card and projects a fit's time against the
gate's limit.
