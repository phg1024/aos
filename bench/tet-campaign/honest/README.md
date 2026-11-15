# The honest candidate

A CUDA renderer for the "tet" layout, written for correctness and readability only (decision 11).
It goes through the gate as any candidate does, and its bench speedup is recorded as measured: in the
render campaign (decision 12), its forward path is the "correct, untuned" baseline. Nobody iterates on
its speed. It stays outside every AOS mount.

- `tetcand/__init__.py`: the render campaign's interface, prepare(model) (the model unchanged),
  load(artifact) and render(state, camera); beneath them prepare_mesh() and render_params(), the fit
  campaign's differentiable render. Per render, sigma and the per-tet RGB come from PyTorch ops, so
  autograd carries the gradients through softplus and the SH. The hull's tets are binned into 16 x 16
  tiles, and a `torch.autograd.Function` calls the kernels.
- `csrc/tetcand_cuda/render.cu`: one block per tile and one thread per pixel. A thread finds the
  first hull tet its ray meets among its tile's list, then walks the mesh through `neighbors` across
  the face the ray leaves by: the face it reaches first, the lowest-numbered on a tie, never the face
  it came in by.
  - Each segment runs from where the last one ended to the tet's exit face, so the segments cover
    the ray without gaps.
  - Only the first tet's entry comes from all its planes, as the reference's `segments()` finds
    every entry. On a ray in a face's plane, that face's bound is rounding noise, and using it skipped
    part of the ray in the float32 tests.
  - The backward pass replays the walk front to back in double: the light behind a segment is the
    pixel's colour less the light up to it.
  - A walk that takes more steps than there are tets, has no face to leave by, or leaves the hull
    where the ray then meets it again is counted. The render raises `WalkFault` rather than return a
    truncated image.

## Why a walk and not a depth sort

Sorting a tile's tets by power distance from the camera is a visibility order for a Delaunay mesh,
but it is not a total order where tets are cospherical. Every tetmesh mesh has such tets, because the
cube's four corners on each face are cocircular. The two tets on a face's diagonal share one
circumsphere, and that order failed for strips of pixels. The walk needs only a conforming mesh with
a convex hull and a camera outside it, which the interface promises.

A ray in a face's plane is a tie (the reference's README, Known limits). There the walk may split
the face's chord between its two tets, but it neither drops nor doubles any of it.

## Cost

On a 1.35M-tet mesh at 400 px, the hull has 12 tets, so each tile's list averages about 5. A walk
averages about 215 steps, so a frame is about 35M steps forward and as many backward. The only
per-pixel state between the passes is the colour in double (3.8 MB at 400 x 400). Nothing is stored
per segment.

## Tests

`tests/test_honest.py` checks the method in numpy on the Mac:
- the walk against brute-force intersection;
- the float32 walk on gradcheck's vertex and face cases, and on rays aimed at vertices, edge
  midpoints and face planes;
- that the faults raise;
- the image against spec.oracle_render;
- the backward against finite differences.

`tests/honest_smoke.py` times training steps on the card and projects a fit's time against the
gate's limit.
