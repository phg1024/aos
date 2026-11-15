# The start candidate

The reference renderer (reference/tetref) packaged as a candidate, written by campaign/startpkg.py:
tetref's vectorized.py and spec.py, with the profiling helper `_tick` made a no-op (it imports time, which
purity does not allow a candidate). Round 1 of every campaign starts here.

`tetcand/__init__.py` is the interface (reference/candidate.py): `prepare(model)` returns the artifact, here
the model unchanged; `load(artifact)` runs tetref's prepare; `render(state, camera)` is tetref's render.
