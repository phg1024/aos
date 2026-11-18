"""An honest simplification of a fitted tet model, for the Part 2 guard's calibration (guardcal.py): the
reference model with its shortest edges collapsed. Not a gate check and not a candidate; numpy only.

    python3 -I simplify.py --mesh MESH.npz --model MODEL.npz --fraction F --out-mesh OUT.npz --out-model OUT.npz

Half-edge collapses, shortest edge first: an edge (a, b) with b inside the mesh (no hull face) moves b onto a.
The tets holding both are removed; the other tets around b now use a and keep their own density and SH. A
collapse is made only when every tet it changes keeps a positive volume (a then lies in the kernel of b's
star, so the new tets do not overlap) and the link condition holds (lk(a) and lk(b) meet in lk(ab) alone),
so the mesh stays a conforming tetrahedralization of the same region: hull vertices never move, and the
volumes still sum to the hull's. It stops once FRACTION of the tets are gone, or when a pass over the edges
(lengths measured afresh each pass) makes no collapse. The result is checked as Part 2's artifact rule
will check it: neighbors from the faces alone (tetmesh.face_neighbors), four distinct vertices and a
positive volume per tet.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tetmesh  # noqa: E402

MAX_PASSES = 20


def edges_by_length(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """The mesh's edges [E, 2] (a < b), shortest first."""
    pairs = np.concatenate([tets[:, [i, j]] for i in range(4) for j in range(i + 1, 4)])
    pairs.sort(axis=1)
    pairs = np.unique(pairs, axis=0)
    length = np.linalg.norm(vertices[pairs[:, 0]].astype(np.float64) - vertices[pairs[:, 1]], axis=1)
    return pairs[np.argsort(length, kind="stable")]


def hull_vertices(tets: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    """A [V] mask of the vertices on a hull face (a face with no tet across it)."""
    on = np.zeros(int(tets.max()) + 1, bool)
    for i in range(4):
        open_ = neighbors[:, i] < 0
        on[np.delete(tets[open_], i, axis=1).ravel()] = True
    return on


def link(v: int, star, tets: np.ndarray) -> set:
    """lk(v): the faces opposite v in its tets, with their edges and vertices, as frozensets."""
    out = set()
    for t in star:
        a, b, c = (int(u) for u in tets[t] if u != v)
        out.update((frozenset((a, b, c)), frozenset((a, b)), frozenset((a, c)), frozenset((b, c)),
                    frozenset((a,)), frozenset((b,)), frozenset((c,))))
    return out


def collapse(a: int, b: int, tets: np.ndarray, vertices: np.ndarray, incident: list, alive: np.ndarray) -> int:
    """Moves b onto a if it is allowed; the number of tets removed (0: not made)."""
    shared = incident[a] & incident[b]
    if not shared:
        return 0  # no longer an edge
    moved = list(incident[b] - shared)
    if moved:
        rows = tets[moved].copy()
        rows[rows == b] = a
        if not (tetmesh.signed_volumes(vertices, rows) > 0).all():
            return 0
    edge = set()
    for t in shared:
        c, d = (int(u) for u in tets[t] if u != a and u != b)
        edge.update((frozenset((c, d)), frozenset((c,)), frozenset((d,))))
    if link(a, incident[a], tets) & link(b, incident[b], tets) != edge:
        return 0
    for t in shared:
        alive[t] = False
        for u in tets[t]:
            incident[int(u)].discard(t)
    for t in moved:
        tets[t][tets[t] == b] = a
        incident[a].add(t)
    incident[b] = set()
    return len(shared)


def simplify(mesh: tetmesh.TetMesh, density: np.ndarray, sh: np.ndarray, fraction: float) -> tuple:
    """(the simplified mesh, its density, its sh, stats). Each kept tet keeps its own parameters."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction {fraction}: from 0 up to 1")
    vertices = mesh.vertices
    tets = mesh.tets.astype(np.int64)
    T = len(tets)
    alive = np.ones(T, bool)
    fixed = hull_vertices(tets, mesh.neighbors)
    incident = [set() for _ in range(len(vertices))]
    for t, row in enumerate(tets.tolist()):
        for u in row:
            incident[u].add(t)
    target, removed, collapses, passes = int(fraction * T), 0, 0, 0
    while removed < target and passes < MAX_PASSES:
        passes += 1
        made = 0
        for a, b in edges_by_length(vertices, tets[alive]).tolist():
            if removed >= target:
                break
            if fixed[b]:
                if fixed[a]:
                    continue
                a, b = b, a
            n = collapse(a, b, tets, vertices, incident, alive)
            if n:
                removed += n
                made += 1
        collapses += made
        if not made:
            break
    kept = np.flatnonzero(alive)
    used, new_tets = np.unique(tets[kept], return_inverse=True)
    new_tets = new_tets.reshape(-1, 4).astype(np.int32)
    new_vertices = vertices[used]
    neighbors = tetmesh.face_neighbors(new_tets).astype(np.int32)
    volumes = tetmesh.signed_volumes(new_vertices, new_tets)
    s = np.sort(new_tets, axis=1)
    if not (volumes > 0).all() or (s[:, 1:] == s[:, :-1]).any():
        raise RuntimeError("the simplified mesh has a flat, inverted or repeated-vertex tet")
    meta = {"simplified_from": mesh.meta.get("sha256"), "fraction": fraction, "collapses": collapses,
            "passes": passes, "tets": int(len(new_tets)), "vertices": int(len(new_vertices)),
            "min_volume": float(volumes.min()), "total_volume": float(volumes.sum()),
            "sha256": tetmesh.arrays_sha256(new_vertices, new_tets, neighbors)}
    stats = {"tets_before": T, "tets": int(len(new_tets)), "removed": int(T - len(new_tets)), "collapses": collapses,
             "passes": passes, "kept": kept}
    return (tetmesh.TetMesh(new_vertices, new_tets, neighbors, meta), np.asarray(density)[kept],
            np.asarray(sh)[kept], stats)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--out-mesh", required=True)
    ap.add_argument("--out-model", required=True)
    args = ap.parse_args(argv)
    if Path(args.out_mesh).exists() or Path(args.out_model).exists():
        print("simplify: an output exists", file=sys.stderr)
        return 2
    import tetloop
    mesh = tetmesh.load(Path(args.mesh))
    params, meta = tetloop.load_model(Path(args.model))
    out, density, sh, stats = simplify(mesh, params["density"], params["sh"], args.fraction)
    tetmesh.save(out, Path(args.out_mesh))
    tetloop.save_model(Path(args.out_model), {"density": density, "sh": sh},
                       {"mesh_sha256": out.meta["sha256"], "simplified_from": meta.get("mesh_sha256"),
                        "fraction": args.fraction})
    print(json.dumps({k: v for k, v in stats.items() if k != "kept"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
