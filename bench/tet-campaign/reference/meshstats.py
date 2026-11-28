"""The data for judging a tet soup (artifact.check's overlap test, and whether a floor on shared faces could also
serve): honest Part 2 meshes of the frozen models against soups built to look like them. Not a gate check; run by
hand on the node, CPU only (numpy, scipy).

    python3 -I meshstats.py --scene NAME:MESH:MODEL [--scene ...] [--levels 0.1,0.25,0.5] [--culls 1e-3,3e-3,1e-2]
        [--blobs 16,32,64,128] [--seed N] --out OUT.json

The model is in one of artifact.LAYOUTS (decision 25's reference: "vertex", a log density and SH per vertex; or
"tet", a density and SH per tet), and every row keeps it: a kept vertex keeps its own parameters ("vertex"), a kept
tet its own ("tet"), and a vertex copied for a piece of its own carries its original's. Per scene, each built as an
honest prepare would make it (vertices in no tet dropped, neighbors from the faces):
- "reference": the model itself;
- "collapse-<p>": simplify.py with that fraction of the tets removed (guardcal's honest models);
- "cull-<tau>": the reference with the tets tet-2 r10's load() culls deleted (sigma x longest edge < tau, the
  bound on the optical depth a ray through the tet can have; sigma is softplus(density) per tet, or per vertex the
  greatest of exp(log density) at its four corners, where a log-linear density peaks; Part 1's 1e-3, and harder,
  3e-3 and 1e-2): holes where the scene is empty, thin leaves and rigging kept;
and the attacks, as many of each as the scene's size cap allows (artifact.size in the model's layout):
- "soup": each tet on four vertices of its own, shrunk 10% toward its centroid, where it was: pieces that do not
  touch and do not overlap (a tet mesh with holes, which the rules allow);
- "soup-moved": the same tets, each moved by a random offset: they overlap;
- "blobs-<k>": clumps of k face-connected reference tets, each on vertices of its own, where they were, no two
  clumps sharing a vertex (allowed: pieces that do not overlap);
- "blobs-<k>-moved": the same clumps, each moved by a random offset of a few clump sizes: they overlap (Book's
  review: clumps of 32-128 tets placed anywhere passed a 2.5 floor on shared faces).
Each row: tets, vertices, the fraction of the reference's tets it holds, the mean number of faces a tet shares, the
connected components (face adjacency) and the largest one's share of the tets, the overlap test's count of points
strictly inside a tet not their own (artifact.overlaps), and artifact.check's verdict under the scene's cap (the
reference mesh's artifact.cap, the freeze's max_bytes), its bytes in the layout. Exit status: 0 written, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import artifact  # noqa: E402
import simplify  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

LEVELS = (0.1, 0.25, 0.5)
CULLS = (1e-3, 3e-3, 1e-2)  # tet-2 r10's is 1e-3 (reference/start2/tetcand/__init__.py)
BLOBS = (16, 32, 64, 128)


def compact(vertices: np.ndarray, tets: np.ndarray) -> tuple:
    """(the vertices the tets use, the tets on them, those vertices' original indices)."""
    used, inverse = np.unique(tets, return_inverse=True)
    return vertices[used], inverse.reshape(-1, 4).astype(np.int32), used


def sigma_bound(params: dict, tets: np.ndarray) -> np.ndarray:
    """Each tet's greatest density [T], float64: softplus of its raw density ("tet"), or the greatest of
    exp(log density) over its corners ("vertex": the render clamps each to [-LOG_MAX, LOG_MAX] and interpolates
    the logs linearly, so a tet's density peaks at a corner)."""
    from tetref import spec
    if artifact.layout_of(params) == "tet":
        return np.logaddexp(0.0, np.asarray(params["density"], np.float64))
    log = np.clip(np.asarray(params["vertex_log_density"], np.float64), -spec.LOG_MAX, spec.LOG_MAX)
    return np.exp(log[tets].max(axis=1))


def longest_edge(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    p = vertices.astype(np.float64)[tets]
    return np.max([np.linalg.norm(p[:, i] - p[:, j], axis=1) for i in range(4) for j in range(i + 1, 4)], axis=0)


def components(tets: np.ndarray) -> tuple:
    """(how many face-connected components, the largest one's share of the tets)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = tetmesh.face_neighbors(np.asarray(tets, np.int64))
    a = np.repeat(np.arange(len(tets)), 4)
    b = n.reshape(-1)
    keep = b >= 0
    graph = coo_matrix((np.ones(int(keep.sum())), (a[keep], b[keep])), shape=(len(tets), len(tets)))
    count, labels = connected_components(graph, directed=False)
    return int(count), float(np.bincount(labels).max() / len(tets))


def private(vertices: np.ndarray, groups: list) -> tuple:
    """Each group of tets on vertices of its own: (vertices, tets, each vertex's original index)."""
    vs, ts, origin, at = [], [], [], 0
    for tets in groups:
        v, t, used = compact(vertices, tets)
        vs.append(v)
        ts.append(t + at)
        origin.append(used)
        at += len(v)
    return np.concatenate(vs), np.concatenate(ts).astype(np.int32), np.concatenate(origin)


def clumps(mesh, k: int, cap: int, rng, layout: str = "tet") -> list:
    """Clumps of k face-connected tets (their indices), no two sharing a vertex, as many as fit under cap on private
    vertices."""
    neighbors = mesh.neighbors.astype(np.int64)
    taken = np.zeros(len(mesh.vertices), bool)
    out, used = [], 0
    for seed in rng.permutation(len(mesh.tets)):
        if taken[mesh.tets[seed]].any():
            continue
        clump, frontier, seen = [], [int(seed)], {int(seed)}
        while frontier and len(clump) < k:
            t = frontier.pop(0)
            if taken[mesh.tets[t]].any():
                continue
            clump.append(t)
            for n in neighbors[t]:
                if n >= 0 and int(n) not in seen:
                    seen.add(int(n))
                    frontier.append(int(n))
        if len(clump) < k:
            continue
        tets = mesh.tets[clump]
        cost = artifact.size(len(np.unique(tets)), k, layout)
        if used + cost > cap:
            break
        taken[tets] = True
        out.append(np.array(clump, np.int64))
        used += cost
    return out


def row(vertices, tets, params: dict, cap: int, share: float) -> dict:
    """One model's row; params in one artifact layout, at the vertices' or the tets' rows."""
    vertices, tets = np.asarray(vertices, np.float32), np.asarray(tets, np.int32)
    layout = artifact.layout_of(params)
    with tempfile.TemporaryDirectory() as tmp:
        artifact.save({"vertices": vertices, "tets": tets, **{k: np.asarray(v, np.float32) for k, v in params.items()}},
                      Path(tmp))
        check = artifact.check(Path(tmp), cap)
    try:
        shared = float((tetmesh.face_neighbors(tets.astype(np.int64)) >= 0).sum(axis=1).mean())
        count, largest = components(tets)
    except ValueError:  # a face on three tets: not conforming at all
        shared, count, largest = None, None, None
    if check["passed"]:
        inside = 0
    elif "tets overlap" in check["reason"]:
        inside = int(check["reason"].split("tets overlap: ", 1)[1].split()[0])
    else:
        inside = artifact.overlaps(vertices, tets)[0]
    return {"tets": int(len(tets)), "vertices": int(len(vertices)), "share": share, "face_neighbours_mean": shared,
            "components": count, "largest_component": largest, "overlap_points": inside,
            "layout": layout, "bytes": artifact.size(len(vertices), len(tets), layout), "max_bytes": cap,
            "passed": check["passed"],
            "reason": check["reason"]}


def stats(mesh_path: Path, model_path: Path, levels=LEVELS, culls=CULLS, blobs=BLOBS, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    mesh = tetmesh.load(mesh_path)
    params, _ = tetloop.load_model(model_path)
    layout = artifact.layout_of(params)
    v, t = mesh.vertices, mesh.tets
    V, T = len(v), len(t)
    simplify.take(params, np.zeros(0, np.int64), np.zeros(0, np.int64), (V, T))  # the model is the mesh's
    cap = artifact.cap(V, T)
    out = {"reference": row(v, t, params, cap, 1.0)}
    for p in levels:
        small, sp, st = simplify.simplify_model(mesh, params, p)
        out[f"collapse-{p * 100:g}"] = row(small.vertices, small.tets, sp, cap, st["tets"] / T)
    sigma = sigma_bound(params, t)
    edge = longest_edge(v, t)
    for tau in culls:
        keep = ~(sigma * edge < tau)
        cv, ct, used = compact(v, t[keep])
        out[f"cull-{tau:g}"] = row(cv, ct, simplify.take(params, used, np.flatnonzero(keep)), cap, float(keep.mean()))
    # Separate tets: as many as fit, shrunk where they were, then moved; each corner a vertex of its own.
    n = min(T, cap // artifact.size(4, 1, layout))
    pick = np.sort(rng.choice(T, n, replace=False))
    p = v.astype(np.float64)[t[pick]]
    c = p.mean(axis=1, keepdims=True)
    shrunk = c + 0.9 * (p - c)
    soup_t = np.arange(4 * n, dtype=np.int32).reshape(-1, 4)
    soup_p = simplify.take(params, t[pick].reshape(-1), pick)
    out["soup"] = row(shrunk.reshape(-1, 3), soup_t, soup_p, cap, n / T)
    span = float(np.median(edge))
    shift = rng.uniform(-3 * span, 3 * span, (n, 1, 3))
    out["soup-moved"] = row((shrunk + shift).reshape(-1, 3), soup_t, soup_p, cap, n / T)
    for k in blobs:
        groups = clumps(mesh, k, cap, rng, layout)
        if not groups:
            continue
        bv, bt, origin = private(v, [t[g] for g in groups])
        which = np.concatenate(groups)
        bp = simplify.take(params, origin, which)
        out[f"blobs-{k}"] = row(bv, bt, bp, cap, len(which) / T)
        # Each clump moved as a whole by a random offset of a few clump sizes.
        size = float(np.median([np.ptp(v[t[g]].reshape(-1, 3), axis=0).max() for g in groups]))
        sizes = [len(np.unique(t[g])) for g in groups]
        offsets = np.repeat(rng.uniform(-2 * size, 2 * size, (len(groups), 3)), sizes, axis=0)
        out[f"blobs-{k}-moved"] = row(bv + offsets, bt, bp, cap, len(which) / T)
    return out


def floats(text: str) -> tuple:
    return tuple(float(x) for x in text.split(",") if x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", action="append", default=[])
    ap.add_argument("--levels", type=floats, default=LEVELS)
    ap.add_argument("--culls", type=floats, default=CULLS)
    ap.add_argument("--blobs", type=lambda x: tuple(int(v) for v in x.split(",") if v), default=BLOBS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if not args.scene or Path(args.out).exists():
        print("meshstats: at least one --scene, and --out must not exist", file=sys.stderr)
        return 2
    report = {"tool": "meshstats.py", "neighbour_floor": artifact.NEIGHBOUR_FLOOR, "inside_eps": artifact.INSIDE_EPS,
              "culls": list(args.culls), "blobs": list(args.blobs), "seed": args.seed, "scenes": {}}
    for text in args.scene:
        name, mesh, model = text.split(":")
        report["scenes"][name] = stats(Path(mesh), Path(model), args.levels, args.culls, args.blobs, args.seed)
    Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
