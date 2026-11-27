"""Error-driven refinement of a Delaunay tet mesh with fixed vertices: add points where the image error is,
remove vertices whose star is transparent, re-mesh, and carry each tet's parameters over. numpy and scipy only.

DESIGN.md (recipe B) says why. The pieces, each tested on its own:
- tet_scale: h = the edge of the regular tet of the same volume, for a tet's opacity 1 - exp(-sigma h);
- select: k distinct tets drawn in proportion to a score, without replacement (Gumbel top-k);
- sample_in_tets: one point inside each picked tet, at Dirichlet(alpha) barycentric coordinates (alpha > 1
  keeps it off the faces);
- prunable: vertices every one of whose tets has opacity below a threshold; the cube's corners (the first
  CORNERS vertices, tetmesh.triangulate) never;
- locate: the tet containing each query point, by a vectorized visibility walk over the neighbours from a
  start tet (the nearest centroid), with the nearest centroid's tet as the fallback for a query the walk
  does not settle;
- remesh: all of it: the new point set (kept old points, then the new ones), tetmesh.triangulate, and for
  each new tet the old tet containing its centroid (index), which carries density, colour and Adam's moments.
Removing a vertex from a Delaunay mesh re-meshes only its star, so a pruned vertex whose star was transparent
leaves the image as it was; an added point re-meshes the tets whose circumspheres hold it, and each new tet
takes the value of the old tet under its centroid.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import tetmesh  # noqa: E402

CORNERS = 8  # tetmesh.triangulate puts the cube's corners first
# A barycentric coordinate this far below zero still counts as inside: the walk's tolerance on a face.
INSIDE_EPS = 1e-9
MAX_STEPS = 4000
LOCATE_CHUNK = 1 << 20


def tet_scale(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """[T]: the edge of the regular tet with each tet's volume, (6 sqrt(2) V)^(1/3)."""
    volume = np.abs(tetmesh.signed_volumes(vertices, tets))
    return np.cbrt(6.0 * math.sqrt(2.0) * volume)


def opacity(sigma: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return -np.expm1(-np.asarray(sigma, np.float64) * scale)


def select(score: np.ndarray, k: int, rng) -> np.ndarray:
    """k distinct indices drawn in proportion to score (non-negative), without replacement, sorted; fewer
    when fewer than k scores are positive."""
    score = np.asarray(score, np.float64)
    if (score < 0).any() or not np.isfinite(score).all():
        raise ValueError("scores must be finite and non-negative")
    positive = np.nonzero(score > 0)[0]
    k = min(int(k), len(positive))
    if k <= 0:
        return np.zeros(0, np.int64)
    keys = np.log(score[positive]) + rng.gumbel(size=len(positive))
    top = np.argpartition(-keys, k - 1)[:k]
    return np.sort(positive[top])


def sample_in_tets(vertices: np.ndarray, tets: np.ndarray, picked: np.ndarray, rng, alpha: float = 2.0,
                   with_barycentrics: bool = False):
    """[len(picked), 3] float64: a point inside each picked tet, at Dirichlet(alpha, alpha, alpha, alpha)
    barycentric coordinates (also returned, [len(picked), 4], with with_barycentrics)."""
    lam = rng.dirichlet([alpha] * 4, size=len(picked))
    corners = np.asarray(vertices, np.float64)[np.asarray(tets)[picked]]  # [k, 4, 3]
    points = np.einsum("kj,kjc->kc", lam, corners)
    return (points, lam) if with_barycentrics else points


def prunable(vertices: np.ndarray, tets: np.ndarray, tet_opacity: np.ndarray, threshold: float) -> np.ndarray:
    """[V] bool: vertices all of whose tets have opacity below threshold; never a cube corner, and never a
    vertex in no tet."""
    V = len(vertices)
    worst = np.full(V, -1.0)
    flat = np.asarray(tets).reshape(-1)
    np.maximum.at(worst, flat, np.repeat(np.asarray(tet_opacity, np.float64), 4))
    keep = (worst < 0) | (worst >= threshold)
    keep[:CORNERS] = True
    return ~keep


def barycentric(vertices: np.ndarray, tets: np.ndarray, tet: np.ndarray, points: np.ndarray) -> np.ndarray:
    """[n, 4] barycentric coordinates of points[i] in tet[i] (float64)."""
    p = np.asarray(vertices, np.float64)[np.asarray(tets)[tet]]  # [n, 4, 3]
    M = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], axis=2)  # columns
    rest = np.linalg.solve(M, (points - p[:, 0])[..., None])[..., 0]
    return np.concatenate([1.0 - rest.sum(1, keepdims=True), rest], axis=1)


def centroids(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    return np.asarray(vertices, np.float64)[np.asarray(tets)].mean(axis=1)


def locate(vertices: np.ndarray, tets: np.ndarray, neighbors: np.ndarray, points: np.ndarray,
           start: np.ndarray | None = None, max_steps: int = MAX_STEPS) -> tuple:
    """(tet [n], settled [n]): for each point, a tet containing it (every barycentric coordinate at least
    -INSIDE_EPS), found by walking from start (default: the tet of the nearest centroid) across the face
    opposite the most negative coordinate. A point the walk leaves the mesh for, or does not settle within
    max_steps, keeps the start tet, with settled False."""
    points = np.asarray(points, np.float64)
    neighbors = np.asarray(neighbors)
    if start is None:
        from scipy.spatial import cKDTree
        start = cKDTree(centroids(vertices, tets)).query(points)[1]
    tet = np.asarray(start, np.int64).copy()
    settled = np.zeros(len(points), bool)
    for lo in range(0, len(points), LOCATE_CHUNK):
        idx = np.arange(lo, min(lo + LOCATE_CHUNK, len(points)))
        cur = tet[idx].copy()
        active = np.arange(len(idx))  # positions in idx still walking
        for _ in range(max_steps):
            if len(active) == 0:
                break
            lam = barycentric(vertices, tets, cur[active], points[idx[active]])
            worst = lam.argmin(axis=1)
            inside = lam[np.arange(len(active)), worst] >= -INSIDE_EPS
            settled[idx[active[inside]]] = True
            moving = active[~inside]
            nxt = neighbors[cur[moving], worst[~inside]]
            onward = nxt >= 0
            cur[moving[onward]] = nxt[onward]
            active = moving[onward]
        tet[idx] = np.where(settled[idx], cur, tet[idx])
    return tet, settled


def remesh(mesh: tetmesh.TetMesh, add: np.ndarray, drop: np.ndarray) -> tuple:
    """(new mesh, index [T_new], settled fraction): the old mesh's vertices without drop (a [V] bool mask;
    the corners are never dropped) and with the points add, triangulated (tetmesh.triangulate, which puts
    the corners first again); index[t] is the old tet containing new tet t's centroid."""
    drop = np.asarray(drop, bool)
    if drop[:CORNERS].any():
        raise ValueError("the cube's corners are never dropped")
    kept = np.asarray(mesh.vertices, np.float64)[CORNERS:][~drop[CORNERS:]]
    inside = np.concatenate([kept, np.asarray(add, np.float64).reshape(-1, 3)])
    extent = float(mesh.meta.get("extent", tetmesh.EXTENT))
    new = tetmesh.triangulate(inside, extent)
    index, settled = locate(mesh.vertices, mesh.tets, mesh.neighbors, centroids(new.vertices, new.tets))
    return new, index, float(settled.mean()) if len(settled) else 1.0


def growth_plan(inside_points: int, tets: int, peak_mib: float | None, growth: float, budget_mib: float,
                max_tets: int, credit: float = 1.0) -> dict:
    """How many points a stage adds, and what bounded it: {"add", "g" (the factor taken), "reason"}. The factor is
    min(growth * credit, budget / peak), so a stage whose peak was near the budget grows little ("budget" when that
    binds, "growth" otherwise), and no more than the tets per point now allow under max_tets ("max_tets"). credit
    (growth_credit, 1 unless the recipe asks) lets a stage make up what the budget held back earlier."""
    cap = growth * max(1.0, credit)
    g = cap if not peak_mib else min(cap, budget_mib / peak_mib)
    reason = "budget" if peak_mib and budget_mib / peak_mib < cap else "growth"
    want = max(0, int(round(inside_points * (g - 1.0))))
    per_point = tets / max(1, inside_points + CORNERS)
    room = int((max_tets / per_point) - (inside_points + CORNERS)) if per_point > 0 else want
    if room < want:
        want, reason = max(0, room), "max_tets"
    return {"add": want, "g": float(g), "reason": reason}


def growth_credit(growth: float, taken) -> float:
    """The credit (growth_plan) after re-meshes that took the factors in taken: what the budget held them under
    growth each, in all, so the schedule's size growth ** k can be caught up once the budget allows; at least 1 and
    at most growth, so no one step takes more than growth squared."""
    taken = list(taken)
    have = float(np.prod(np.asarray(taken, np.float64))) if taken else 1.0
    return float(min(growth, max(1.0, growth ** len(taken) / have)))


def growth_points(inside_points: int, tets: int, peak_mib: float | None, growth: float, budget_mib: float,
                  max_tets: int) -> int:
    """growth_plan's count alone."""
    return growth_plan(inside_points, tets, peak_mib, growth, budget_mib, max_tets)["add"]


def match_tets(old_tets: np.ndarray, new_tets: np.ndarray) -> np.ndarray:
    """[T_new] int64: the old tet with the same four vertices (in any order) as each new tet, or -1. Vertex indices
    must mean the same points in both (a rebuild of the same vertex set)."""
    def keys(tets):
        s = np.sort(np.asarray(tets, np.int64), axis=1)
        return np.ascontiguousarray(s).view(np.dtype((np.void, s.dtype.itemsize * 4))).ravel()
    old, new = keys(old_tets), keys(new_tets)
    if len(old) == 0:
        return np.full(len(new), -1, np.int64)
    order = np.argsort(old, kind="stable")
    pos = np.minimum(np.searchsorted(old[order], new), len(old) - 1)
    found = old[order][pos] == new
    return np.where(found, order[pos], -1).astype(np.int64)


def tet_heights(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """[T, 4]: each vertex's height over its opposite face, 3 V / (that face's area)."""
    p = np.asarray(vertices, np.float64)[np.asarray(tets)]
    vol = np.abs(tetmesh.signed_volumes(vertices, tets))
    out = np.empty((len(p), 4))
    for i in range(4):
        a, b, c = (p[:, j] for j in range(4) if j != i)
        area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        out[:, i] = 3.0 * vol / area
    return out


def vertex_budgets(vertices: np.ndarray, tets: np.ndarray, fraction: float) -> np.ndarray:
    """[V]: fraction of the smallest height (any vertex over its opposite face) among the tets around each vertex;
    0 for a vertex in no tet. How far a vertex may move from where the last rebuild left it."""
    hmin = tet_heights(vertices, tets).min(axis=1)
    out = np.full(len(vertices), np.inf)
    np.minimum.at(out, np.asarray(tets).reshape(-1), np.repeat(hmin, 4))
    out[~np.isfinite(out)] = 0.0
    return fraction * out
