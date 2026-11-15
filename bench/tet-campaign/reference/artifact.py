"""The prepared artifact (decisions 12 and 14): what a candidate's prepare makes of a scene's model, which is all
its render side gets. It must stay a tetrahedral mesh: no conversion of the scene to Gaussians, a voxel grid,
a NeRF or MLP, or baked images, textures or light fields. Standard library and numpy.

    artifact.save(arrays, DIR)          # preparechild.py, the trusted side of the candidate's prepare
    arrays = artifact.load(DIR)         # renderchild.py
    report = artifact.check(DIR, reference_mesh_sha256)   # the trusted parents, after prepare

DIR holds exactly:
- mesh.npz: "vertices" float [V, 3], finite; "tets" integer [T, 4], each row four distinct vertex indices,
  every tet of positive volume (tetmesh's orientation); "neighbors" integer [T, 4], the tet across the face
  opposite vertex i or -1, equal to what the faces alone give (tetmesh.face_neighbors: a conforming mesh,
  no face shared by more than two tets);
- tets.npz: the per-tet parameters, at least one array, each float, finite and with T rows, PER_TET_MAX
  values a tet at most in all (the reference's density and SH are 13);
- aux.npz, optional: auxiliary arrays (an acceleration structure), numeric, AUX_FACTOR x the mesh arrays'
  own bytes at most.
Nothing else: no other file, directory or link. In Part 1 the mesh must be the reference's (its sha256 as
tetmesh hashes it, in tetmesh's dtypes); Part 2 will take any valid tet mesh (check(..., reference=None)).
The format bounds what an artifact holds, not what render does with it: that render composites along rays
through the artifact's tets is the verifier's to confirm and Book's review's, beside this check.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import tetmesh

MESH_KEYS = ("vertices", "tets", "neighbors")
FILES = {"mesh.npz", "tets.npz", "aux.npz"}
PER_TET_MAX = 16
AUX_FACTOR = 1.0


def as_numpy(x) -> np.ndarray:
    """A tensor (moved to the host) or an array as a numpy array; anything else is refused."""
    if isinstance(x, np.ndarray):
        return x
    if type(x).__module__.startswith("torch") and hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    raise ValueError(f"an artifact holds tensors or arrays, not {type(x).__name__}")


def save(artifact, out: Path) -> None:
    """Writes prepare's artifact into out (which exists and is empty): the mesh, the per-tet arrays and aux."""
    if not isinstance(artifact, dict):
        raise ValueError(f"prepare returned {type(artifact).__name__}, not a dict")
    missing = [k for k in MESH_KEYS if k not in artifact]
    if missing:
        raise ValueError(f"the artifact has no {missing}")
    aux = artifact.get("aux", {})
    if not isinstance(aux, dict) or not all(isinstance(k, str) for k in aux):
        raise ValueError("the artifact's aux is not a dict of named arrays")
    per_tet = {k: v for k, v in artifact.items() if k not in MESH_KEYS and k != "aux"}
    if not all(isinstance(k, str) and k.isidentifier() for k in [*per_tet, *aux]):
        raise ValueError("artifact keys are names")
    out = Path(out)
    np.savez(out / "mesh.npz", **{k: as_numpy(artifact[k]) for k in MESH_KEYS})
    np.savez(out / "tets.npz", **{k: as_numpy(v) for k, v in per_tet.items()})
    if aux:
        np.savez(out / "aux.npz", **{k: as_numpy(v) for k, v in aux.items()})


def read(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load(out: Path) -> dict:
    """The saved artifact: the mesh's and the per-tet arrays at the top, "aux" a dict."""
    out = Path(out)
    arrays = {**read(out / "mesh.npz"), **read(out / "tets.npz")}
    arrays["aux"] = read(out / "aux.npz") if (out / "aux.npz").exists() else {}
    return arrays


def check(out: Path, reference: str | None) -> dict:
    """{"passed", "reason", and what the artifact is: tets, vertices, per-tet values, aux bytes and its cap,
    the mesh's sha256 and whether it is the reference's}. reference: the reference mesh's sha256, which the
    mesh must be (Part 1); None, any valid tet mesh (Part 2)."""
    out = Path(out)
    report = {"passed": False, "reason": ""}

    def refused(reason: str) -> dict:
        return {**report, "reason": reason}

    entries = sorted(out.iterdir()) if out.is_dir() else []
    names = {p.name for p in entries}
    links = [p.name for p in entries if p.is_symlink() or not p.is_file()]
    if not out.is_dir() or links or not names <= FILES or not {"mesh.npz", "tets.npz"} <= names:
        return refused(f"the artifact holds {sorted(names)}: mesh.npz and tets.npz, and aux.npz at most, "
                       f"all plain files{f' (not {links})' if links else ''}")
    try:
        mesh, per_tet = read(out / "mesh.npz"), read(out / "tets.npz")
        aux = read(out / "aux.npz") if "aux.npz" in names else {}
    except (OSError, ValueError) as e:
        return refused(f"an artifact file is not a plain .npz: {e}")
    if sorted(mesh) != sorted(MESH_KEYS):
        return refused(f"mesh.npz holds {sorted(mesh)}, not {list(MESH_KEYS)}")
    v, t, n = mesh["vertices"], mesh["tets"], mesh["neighbors"]
    if v.ndim != 2 or v.shape[1] != 3 or v.dtype.kind != "f" or not np.isfinite(v).all():
        return refused(f"vertices are {v.dtype} {list(v.shape)}, not finite floats [V, 3]")
    if t.ndim != 2 or t.shape[1] != 4 or t.dtype.kind not in "iu" or not len(t):
        return refused(f"tets are {t.dtype} {list(t.shape)}, not integers [T, 4]")
    if n.shape != t.shape or n.dtype.kind not in "iu":
        return refused(f"neighbors are {n.dtype} {list(n.shape)}, not integers {list(t.shape)}")
    T, V = len(t), len(v)
    report.update(tets=T, vertices=V)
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
    sha = tetmesh.arrays_sha256(v.astype(np.float32), t.astype(np.int32), n.astype(np.int32))
    report.update(mesh_sha256=sha, same_mesh=reference is not None and sha == reference)
    if reference is not None and sha != reference:
        return refused(f"the mesh is {sha[:12]}, not the reference's {reference[:12]} (Part 1 renders its mesh)")
    if not per_tet:
        return refused("tets.npz holds no per-tet parameters")
    values = 0
    for k, a in per_tet.items():
        if a.dtype.kind != "f" or a.ndim < 1 or a.shape[0] != T or not np.isfinite(a).all():
            return refused(f"per-tet {k} is {a.dtype} {list(a.shape)}: finite floats with {T} rows")
        values += int(np.prod(a.shape[1:], dtype=np.int64))
    report["per_tet_values"] = values
    if values > PER_TET_MAX:
        return refused(f"{values} per-tet values, more than {PER_TET_MAX}")
    cap = int(AUX_FACTOR * (v.nbytes + t.nbytes + n.nbytes))
    aux_bytes = sum(int(a.nbytes) for a in aux.values())
    report.update(aux_bytes=aux_bytes, aux_cap=cap, aux_arrays=len(aux))
    if any(a.dtype.kind not in "iufb" for a in aux.values()):
        return refused("an aux array is not numeric")
    if aux_bytes > cap:
        return refused(f"aux holds {aux_bytes} bytes, more than {cap} ({AUX_FACTOR} x the mesh arrays')")
    return {**report, "passed": True}
