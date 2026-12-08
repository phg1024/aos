"""The prepared artifact (decision 14, Part 2): what a candidate's prepare makes of a scene's model, which is all
its render side gets. It stays a tetrahedral mesh in one of LAYOUTS (decision 25's freeze; the port plan's D1): the
reference's, a log density and a degree-1 SH colour per vertex ("vertex"), or a raw density and an SH colour per tet
("tet", a bake), and nothing else, so no Gaussians, voxel grid, NeRF or MLP, baked images, textures, light fields
or side channel reach load. Standard library and numpy.

    artifact.save(arrays, DIR)          # preparechild.py, the trusted side of the candidate's prepare
    arrays = artifact.load(DIR)         # renderchild.py
    report = artifact.check(DIR, max_bytes)   # the trusted parents, after prepare
    artifact.resave(DIR, OUT)           # the arrays the check read, written afresh: what the gate keeps
    why = artifact.rewritten(DIR, OUT)  # under verify once: OUT is exactly DIR's arrays, so check's verdict holds

prepare returns a dict of tensors (or numpy arrays): "vertices", "tets", one layout's parameters
("vertex_log_density" and "vertex_sh", or "density" and "sh"), and "neighbors" if it likes; save computes neighbors
from the faces (tetmesh.face_neighbors) when they are missing, and refuses any other key or a mix of layouts. DIR
then holds exactly:
- mesh.npz: "vertices" float32 [V, 3], finite; "tets" int32 or int64 [T, 4], each row four distinct vertex
  indices, every tet of positive volume (tetmesh's orientation); "neighbors" integer [T, 4], the tet across the
  face opposite vertex i or -1, equal to what the faces alone give: a conforming mesh, no face shared by more
  than two tets (a set of tets that need not meet face to face is a step toward a splat soup);
- params.npz: exactly one layout's arrays, finite float32: "vertex_log_density" [V] within [-LOG_MAX, LOG_MAX]
  (tetref's spec: the clamp the render applies, so a value past it would carry nothing a render sees) and
  "vertex_sh" [V, 4, 3]; or "density" [T] (raw, before softplus) and "sh" [T, 4, 3].
Nothing else: no other file, array, directory or link, and each .npz exactly its arrays (npz_exact: no other
member, no zip comment, no byte before, between or after the members, none after an array's data). The tets do not
overlap, which is what makes a set of tets a mesh and not a splat soup (overlaps: no tet's centroid and no vertex
strictly inside another tet); no two vertices at one position, and every vertex in a tet. Deleting tets (holes, a
non-convex mesh, pieces that do not touch) stays allowed. The mean number of faces a tet shares is reported, not
judged (NEIGHBOUR_FLOOR is held until meshstats.py's numbers decide it). Its size in its layout, counted in the
reference's dtypes (size()), may not exceed max_bytes (freeze.json "artifact"): cap() of the reference model's mesh,
the larger of the two layouts' sizes there (the per-tet one, so an honest bake of the reference fits), so the
parameters cannot carry a richer model. The format bounds what an artifact holds, not what render does with it: that render composites
along rays through the artifact's tets is the verifier's to confirm and Book's review's, beside this check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import tetmesh
from tetref import spec

MESH_KEYS = ("vertices", "tets", "neighbors")
# Per layout, each parameter's leading axis ("V" a vertex, "T" a tet) and its trailing shape.
LAYOUTS = {"vertex": {"vertex_log_density": ("V", ()), "vertex_sh": ("V", (4, 3))},
           "tet": {"density": ("T", ()), "sh": ("T", (4, 3))}}
PARAM_KEYS = tuple(k for keys in LAYOUTS.values() for k in keys)
FILES = ("mesh.npz", "params.npz")
# A floor on the mean number of face neighbours a tet has, held (None: not judged). Book's review (2026-11-18)
# found 2.5 wrong both ways: overlapping clumps of 32-128 reference tets reach 2.52-2.98, and honest thin structures
# fall under it (a 40% random deletion 2.40, a sheet half a tet-edge thick 2.30, a rod 2.33). The overlap check
# judges a soup instead; meshstats.py reports the mean beside it, and a floor comes back only if it separates
# honest models from attacks with margin.
NEIGHBOUR_FLOOR = None
# The overlap check: barycentric coordinates above this are strictly inside (a vertex on a neighbour's face, or a
# centroid on the line of a shared edge, sits at 0 to rounding).
INSIDE_EPS = 1e-6
_CHUNK = 2_000_000
_BATCH = 5_000  # tets refined together: 1.33M tets (a hull shell to the cube's corners) in 29 s, 2.7 GB at peak
_BITS = 21
_CORNERS = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)], np.int64)


def size(vertices: int, tets: int, layout: str = "tet") -> int:
    """An artifact's bytes in the reference's dtypes: float32 vertices, int32 tets and neighbors, and float32
    parameters, 1 + 12 values a vertex ("vertex") or a tet ("tet"). int64 indices cost nothing extra: the count is
    what is bounded."""
    if layout not in LAYOUTS:
        raise ValueError(f"layout is one of {sorted(LAYOUTS)}, not {layout!r}")
    per = 4 + 48
    return 12 * vertices + 32 * tets + per * (vertices if layout == "vertex" else tets)


def cap(vertices: int, tets: int) -> int:
    """max_bytes for a reference mesh of this size: the larger of the layouts' sizes on it."""
    return max(size(vertices, tets, layout) for layout in LAYOUTS)


def layout_of(keys) -> str:
    """The layout a set of parameter keys is exactly, or ValueError."""
    keys = set(keys)
    for name, params in LAYOUTS.items():
        if keys == set(params):
            return name
    raise ValueError(f"parameters {sorted(keys)}: exactly one of "
                     + ", ".join(str(sorted(p)) for p in LAYOUTS.values()))


def as_numpy(x) -> np.ndarray:
    """A tensor (moved to the host) or an array as a numpy array; anything else is refused."""
    if isinstance(x, np.ndarray):
        return x
    if type(x).__module__.startswith("torch") and hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    raise ValueError(f"an artifact holds tensors or arrays, not {type(x).__name__}")


def save(artifact, out: Path) -> None:
    """Writes prepare's artifact into out (which exists and is empty): the mesh and one layout's parameters."""
    if not isinstance(artifact, dict):
        raise ValueError(f"prepare returned {type(artifact).__name__}, not a dict")
    missing = [k for k in ("vertices", "tets") if k not in artifact]
    if missing:
        raise ValueError(f"the artifact has no {missing}")
    extra = sorted(str(k) for k in artifact if k not in (*MESH_KEYS, *PARAM_KEYS))
    if extra:
        raise ValueError(f"the artifact holds {extra}: only {list(MESH_KEYS)} and one layout's parameters reach "
                         f"load (decision 14)")
    params = [k for k in artifact if k in PARAM_KEYS]
    layout_of(params)
    arrays = {k: as_numpy(v) for k, v in artifact.items()}
    if "neighbors" not in arrays:
        arrays["neighbors"] = tetmesh.face_neighbors(np.asarray(arrays["tets"]).astype(np.int64))
    out = Path(out)
    np.savez(out / "mesh.npz", **{k: arrays[k] for k in MESH_KEYS})
    np.savez(out / "params.npz", **{k: arrays[k] for k in params})


def npz_names(path: Path) -> list:
    """The array names an .npz's members give (<name>.npy), read from its zip directory alone."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as zf:
            names = [i.filename for i in zf.infolist()]
    except (OSError, zipfile.BadZipFile) as e:
        raise ValueError(f"not a zip: {e}") from None
    if not all(n.endswith(".npy") for n in names):
        raise ValueError(f"members {sorted(names)} are not all .npy")
    return [n[:-4] for n in names]


def npz_exact(path: Path, keys) -> str | None:
    """Why path is not exactly an .npz of these arrays (as np.savez writes one, stored), or None: its zip members
    are exactly <key>.npy, stored and contiguous from the first byte to the central directory, which ends the file
    with no comment; each member holds its array's header and data and nothing after them."""
    import struct
    import zipfile
    try:
        data = Path(path).read_bytes()
        zf = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        return f"not a zip: {e}"
    with zf:
        infos = sorted(zf.infolist(), key=lambda i: i.header_offset)
        if sorted(i.filename for i in infos) != sorted(f"{k}.npy" for k in keys):
            return f"members {sorted(i.filename for i in infos)}, not {sorted(f'{k}.npy' for k in keys)}"
        if zf.comment or data.rfind(b"PK\x05\x06") != len(data) - 22:
            return "a zip comment or bytes after the zip's end"
        at = 0
        for info in infos:
            if info.header_offset != at or info.compress_type != zipfile.ZIP_STORED:
                return f"bytes before {info.filename}, or it is compressed"
            name_len, extra_len = struct.unpack("<HH", data[at + 26:at + 30])
            at += 30 + name_len + extra_len + info.compress_size
            try:
                with zf.open(info) as f:
                    version = np.lib.format.read_magic(f)
                    if version not in ((1, 0), (2, 0)):
                        return f"{info.filename} is .npy format {version}, not 1.0 or 2.0"
                    read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                                   else np.lib.format.read_array_header_2_0)
                    shape, _, dtype = read_header(f)
                    if dtype.hasobject:
                        return f"{info.filename} holds objects"
                    want = f.tell() + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
            except (ValueError, OSError, zipfile.BadZipFile) as e:
                # A header numpy will not read (over its size limit, malformed): the candidate's, so a refusal.
                return f"{info.filename}'s .npy header is not readable: {str(e)[:200]}"
            if info.file_size != want:
                return f"{info.filename} holds {info.file_size - want} bytes past its array"
        if data.find(b"PK\x01\x02", at) != at:
            return "bytes between the last member and the central directory"
    return None


def _pack(c: np.ndarray) -> np.ndarray:
    return (c[:, 0] << (2 * _BITS)) | (c[:, 1] << _BITS) | c[:, 2]


def overlaps(vertices: np.ndarray, tets: np.ndarray) -> tuple:
    """(how many test points lie strictly inside a tet they do not belong to, the first (point, tet) or None). The
    test points are every tet's centroid and every vertex; a point strictly inside means two tets overlap. Each
    tet is refined top-down over a grid of the points' cells: from cells about its own size, keeping only the
    cells that hold a point and that its four face planes do not exclude, down to cells half the median tet's
    size, whose points are then tested exactly (barycentric coordinates above INSIDE_EPS). Long thin tets (the
    hull's corners') so cost about their length in cells, not their bounding box. Numpy, chunked."""
    v = np.asarray(vertices, np.float64)
    t = np.asarray(tets, np.int64)
    T = len(t)
    p = v[t]
    pts = np.concatenate([p.mean(1), v])
    owner = np.concatenate([np.arange(T), np.full(len(v), -1)])
    # Barycentric planes: l_i(x) = A[t, i] . x + b[t, i]: 1 at vertex i, 0 on the face opposite it.
    A, b = np.empty((T, 4, 3)), np.empty((T, 4))
    for i in range(4):
        q = np.delete(p, i, axis=1)
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        d = -(n * q[:, 0]).sum(1)
        at_i = (n * p[:, i]).sum(1) + d
        A[:, i], b[:, i] = n / at_i[:, None], d / at_i
    reach_of = np.abs(A).sum(2)
    lo, hi = p.min(1), p.max(1)
    extent = (hi - lo).max(1)
    h = max(float(np.median(extent)) / 2, 1e-12)
    origin = np.minimum(pts.min(0), lo.min(0)) - h
    top = int(np.ceil(np.log2(max(extent.max(), float((pts.max(0) - origin).max())) / h))) + 1
    if top + 1 > _BITS:
        raise ValueError("the mesh spans too many cells for the overlap check")
    cells = np.floor((pts - origin) / h).astype(np.int64)
    occupied = [np.unique(_pack(cells >> level)) for level in range(top + 1)]
    keys = _pack(cells)
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    start = np.minimum(top, np.maximum(0, np.ceil(np.log2(np.maximum(extent, 1e-300) / h)).astype(np.int64)))
    found, first = 0, None
    # Tets in batches, each refined to the base cells and tested before the next: the frontier stays small.
    for batch in np.array_split(np.argsort(start, kind="stable"), max(1, T // _BATCH)):
        ft, fc = np.zeros(0, np.int64), np.zeros((0, 3), np.int64)
        for level in range(top, -1, -1):
            size = h * 2.0 ** level
            new = batch[start[batch] == level]
            if len(new):
                clo = np.floor((lo[new] - origin) / size).astype(np.int64)
                chi = np.floor((hi[new] - origin) / size).astype(np.int64)
                for corner in _CORNERS:
                    c = clo + corner
                    inside = (c <= chi).all(1)
                    ft, fc = np.concatenate([ft, new[inside]]), np.concatenate([fc, c[inside]])
            if not len(ft):
                continue
            keep = np.isin(_pack(fc), occupied[level])
            ft, fc = ft[keep], fc[keep]
            centre = origin + (fc + 0.5) * size
            near = np.empty(len(ft), bool)
            for a in range(0, len(ft), _CHUNK):
                s = slice(a, a + _CHUNK)
                l = np.einsum("nij,nj->ni", A[ft[s]], centre[s]) + b[ft[s]]
                near[s] = (l + 0.5 * size * reach_of[ft[s]] >= -INSIDE_EPS).all(1)
            ft, fc = ft[near], fc[near]
            del centre, near
            if level:
                ft, fc = np.repeat(ft, 8), (np.repeat(fc, 8, axis=0) << 1) + np.tile(_CORNERS, (len(fc), 1))
                continue
            s0 = np.searchsorted(keys, _pack(fc), "left")
            count = np.searchsorted(keys, _pack(fc), "right") - s0
            step = max(1, _CHUNK // (int(count.mean()) + 1)) if len(count) else 1
            for a in range(0, len(ft), step):
                nn = count[a:a + step]
                total = int(nn.sum())
                if not total:
                    continue
                ti = np.repeat(ft[a:a + step], nn)
                pi = order[np.repeat(s0[a:a + step], nn) + np.arange(total) - np.repeat(np.cumsum(nn) - nn, nn)]
                other = owner[pi] != ti
                ti, pi = ti[other], pi[other]
                hit = (np.einsum("nij,nj->ni", A[ti], pts[pi]) + b[ti] > INSIDE_EPS).all(1)
                if hit.any() and first is None:
                    first = (int(pi[hit][0]), int(ti[hit][0]))
                found += int(hit.sum())
    return found, first


def resave(src: Path, out: Path) -> None:
    """The checked arrays written afresh into out (which must not exist): exactly the keys check read, so no byte
    of the candidate's files is kept but the arrays'."""
    arrays = load(src)
    out = Path(out)
    out.mkdir()
    np.savez(out / "mesh.npz", **{k: arrays[k] for k in MESH_KEYS})
    np.savez(out / "params.npz", **{k: arrays[k] for k in arrays if k in PARAM_KEYS})


def rewritten(src: Path, out: Path) -> str | None:
    """Why out is not exactly the arrays check read in src, written afresh, or None. out must hold exactly
    mesh.npz and params.npz, plain files, each exactly its arrays (npz_exact) in src's layout, and every array
    equal to src's in dtype, shape and bytes. check's verdict and report are a function of the directory's
    listing, each file's exactness and the arrays alone, so on an out this passes, check gives what it gave on
    src: under verify once (freeze.json "verify_once") it stands in for a second full check after resave."""
    out = Path(out)
    entries = sorted(out.iterdir()) if out.is_dir() else []
    names = {p.name for p in entries}
    links = [p.name for p in entries if p.is_symlink() or not p.is_file()]
    if not out.is_dir() or links or names != set(FILES):
        return (f"the artifact holds {sorted(names)}: exactly mesh.npz and params.npz, plain files"
                f"{f' (not {links})' if links else ''}")
    try:
        layout = layout_of(npz_names(Path(src) / "params.npz"))
    except ValueError as e:
        return f"params.npz: {e}"
    for name, keys in (("mesh.npz", MESH_KEYS), ("params.npz", tuple(LAYOUTS[layout]))):
        why = npz_exact(out / name, keys)
        if why:
            return f"{name} is not exactly its arrays: {why}"
    try:
        want, got = load(src), load(out)
    except (OSError, ValueError) as e:
        return f"an artifact file is not a plain .npz: {e}"
    if sorted(want) != sorted(got):
        return f"it holds {sorted(got)}, not the checked {sorted(want)}"
    for k, a in want.items():
        b = got[k]
        if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            return f"{k} is not the checked array"
    return None


def read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load(out: Path) -> dict:
    """The saved artifact's arrays: the mesh's and its layout's parameters."""
    out = Path(out)
    return {**read(out / "mesh.npz"), **read(out / "params.npz")}


def check(out: Path, max_bytes: int | None) -> dict:
    """{"passed", "reason", and what the artifact is: tets, vertices, bytes and max_bytes, the mesh's sha256}.
    max_bytes None skips the size bound (guardcal's honest models, a test)."""
    out = Path(out)
    report = {"passed": False, "reason": ""}

    def refused(reason: str) -> dict:
        return {**report, "reason": reason}

    entries = sorted(out.iterdir()) if out.is_dir() else []
    names = {p.name for p in entries}
    links = [p.name for p in entries if p.is_symlink() or not p.is_file()]
    if not out.is_dir() or links or names != set(FILES):
        return refused(f"the artifact holds {sorted(names)}: exactly mesh.npz and params.npz, plain files"
                       f"{f' (not {links})' if links else ''}")
    why = npz_exact(out / "mesh.npz", MESH_KEYS)
    if why:
        return refused(f"mesh.npz is not exactly its arrays: {why}")
    try:
        names_p = npz_names(out / "params.npz")
        layout = layout_of(names_p)
    except ValueError as e:
        return refused(f"params.npz: {e}")
    why = npz_exact(out / "params.npz", tuple(LAYOUTS[layout]))
    if why:
        return refused(f"params.npz is not exactly its arrays: {why}")
    try:
        mesh, params = read(out / "mesh.npz"), read(out / "params.npz")
    except (OSError, ValueError) as e:
        return refused(f"an artifact file is not a plain .npz: {e}")
    if sorted(mesh) != sorted(MESH_KEYS):
        return refused(f"mesh.npz holds {sorted(mesh)}, not {list(MESH_KEYS)}")
    report["layout"] = layout
    v, t, n = mesh["vertices"], mesh["tets"], mesh["neighbors"]
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype != np.float32 or not np.isfinite(v).all():
        return refused(f"vertices are {v.dtype} {list(v.shape)}, not finite float32 [V, 3]")
    if t.ndim != 2 or t.shape[1] != 4 or t.dtype not in (np.int32, np.int64) or not len(t):
        return refused(f"tets are {t.dtype} {list(t.shape)}, not int32 or int64 [T, 4]")
    if n.shape != t.shape or n.dtype.kind not in "iu":
        return refused(f"neighbors are {n.dtype} {list(n.shape)}, not integers {list(t.shape)}")
    T, V = len(t), len(v)
    report.update(tets=T, vertices=V, bytes=size(V, T, layout), max_bytes=max_bytes)
    if max_bytes is not None and size(V, T, layout) > max_bytes:
        return refused(f"{V} vertices and {T} tets are {size(V, T, layout)} bytes in the {layout} layout, more "
                       f"than the reference model's cap of {max_bytes}")
    if t.min() < 0 or t.max() >= V:
        return refused("a tet names a vertex that is not there")
    s = np.sort(t, axis=1)
    if (s[:, 1:] == s[:, :-1]).any():
        return refused("a tet repeats a vertex")
    if not (tetmesh.signed_volumes(v, t) > 0).all():
        return refused("a tet's volume is not positive (tetmesh's orientation)")
    try:
        conforming = np.array_equal(tetmesh.face_neighbors(t.astype(np.int64)), n)
    except ValueError as e:
        return refused(f"not a conforming tet mesh: {e}")
    if not conforming:
        return refused("neighbors are not what the tets' faces give: not a conforming tet mesh")
    if len(np.unique(v, axis=0)) != V:
        return refused("two vertices at one position: a tet soup, not a mesh")
    if len(np.unique(t)) != V:
        return refused(f"{V - len(np.unique(t))} vertices in no tet")
    shared = float((n >= 0).sum(axis=1).mean())
    report["face_neighbours_mean"] = shared
    if NEIGHBOUR_FLOOR is not None and shared < NEIGHBOUR_FLOOR:
        return refused(f"a tet shares {shared:.2f} of its faces on average, under {NEIGHBOUR_FLOOR:g}: a tet soup, "
                       f"not a mesh")
    try:
        inside, example = overlaps(v, t)
    except ValueError as e:
        return refused(f"the overlap check cannot place the mesh: {e}")
    if inside:
        what = f"tet {example[0]}'s centroid" if example[0] < T else f"vertex {example[0] - T}"
        return refused(f"tets overlap: {inside} points strictly inside a tet they are not of (the first: {what} in "
                       f"tet {example[1]}); a tet soup, not a mesh")
    report["mesh_sha256"] = tetmesh.arrays_sha256(v, t.astype(np.int32), n.astype(np.int32))
    for k, (axis, tail) in LAYOUTS[layout].items():
        a = params[k]
        lead = V if axis == "V" else T
        if a.dtype != np.float32 or a.shape != (lead, *tail) or not np.isfinite(a).all():
            return refused(f"{k} is {a.dtype} {list(a.shape)}: finite float32 {[lead, *tail]}")
    if layout == "vertex" and np.abs(params["vertex_log_density"]).max() > spec.LOG_MAX:
        return refused(f"vertex_log_density leaves [-{spec.LOG_MAX:g}, {spec.LOG_MAX:g}], the render's clamp")
    return {**report, "passed": True}
