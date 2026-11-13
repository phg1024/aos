"""The reference tet renderer. spec.py says what a render is (numpy, with a slow oracle);
vectorized.py is the PyTorch reference: prepare(vertices, tets) once, render(mesh, params, camera).
prepare, render and CHUNK_ROWS are loaded on first use, so that spec imports without PyTorch."""


def __getattr__(name):
    if name in ("prepare", "render", "CHUNK_ROWS"):
        from . import vectorized
        return getattr(vectorized, name)
    raise AttributeError(name)
