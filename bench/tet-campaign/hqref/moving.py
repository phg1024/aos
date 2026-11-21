"""Stage 2, step 3 (MOVING.md): the vertices move by gradient between Delaunay rebuilds, and never invert a tet.

Motion is fit.py's, when the recipe has "vertices" (VERTICES' fields over it):
- the vertices are a leaf tensor with an Adam of their own, at lr x EDGE (Radiant Foam's rate is for a unit scene;
  the cube's edge is EDGE) decaying to lr_final of it by the end; the cube's corners (refine.CORNERS) stay put, and
  every vertex stays inside the cube, so the mesh's hull is the cube;
- step budgets: at each rebuild each vertex may move at most budget x the smallest height (any vertex over its
  opposite face) among the tets around it (refine.vertex_budgets) from where that rebuild left it; each step is
  projected back into that ball. The budget bounds the motion but cannot prove no tet inverts (a face whose
  vertices move can tilt), so the guard is the signed volumes, on the card after every step: any not positive
  undoes the step and asks for a rebuild now (guard_undos);
- rebuilds: tetmesh.triangulate of the positions as they were when asked, in a thread (Qhull releases the GIL;
  "async" false waits for it, for tests), asked every `interval` iterations, which starts at rebuild_min after the
  start and after each re-mesh and grows by rebuild_growth a rebuild to rebuild_max, and asked at once when
  rebuild_used of the vertices have used their budget;
- the swap, at the first iteration after the thread is done: the same vertices (the triangulation keeps their
  order), the new tets, at the current positions; if a new tet is not positive there, the vertices go back to the
  positions it was triangulated at (swap_reverts, counted apart from guard_undos); each rebuild logs its lag, the
  iterations between asking and applying (Qhull's pace, the real cadence of the motion). Tets with the same four vertices
  keep their parameters and Adam's moments (refine.match_tets); any other takes the old tet under its centroid
  (refine.locate) with its moments zeroed; the vertices' own moments are kept;
- the freeze: at iterations - freeze_last a rebuild is waited for and swapped in, and from then on the vertices are
  fixed: the fit renders with fixed planes (stage 1's path) and the model ends on a Delaunay mesh.
Everything goes to log["vertices"]: the scaled rate, each rebuild (asked, applied, seconds, matched share,
reverted, how much of the budget the vertices used), guard_undos, swap_reverts, budget_forced, the freeze.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import refine
import tetmesh
from tetref import spec

EDGE = 2 * tetmesh.EXTENT
VERTICES = {
    "lr": 2e-4,
    "lr_final": 0.01,
    "budget": 0.3,
    "rebuild_min": 1,
    "rebuild_max": 100,
    "rebuild_growth": 2.0,
    "rebuild_used": 0.1,
    "freeze_last": 2000,
    "async": True,
}
INSIDE = 1e-4  # how far inside the cube's faces a vertex is kept


def merged(overrides: dict | None) -> dict | None:
    if overrides is None:
        return None
    bad = set(overrides) - set(VERTICES)
    if bad:
        raise ValueError(f"unknown vertices fields: {sorted(bad)}")
    v = dict(VERTICES, **overrides)
    if not (v["lr"] > 0 and 0 < v["lr_final"] <= 1 and v["budget"] > 0 and 1 <= v["rebuild_min"] <= v["rebuild_max"]
            and v["rebuild_growth"] >= 1 and 0 < v["rebuild_used"] <= 1 and v["freeze_last"] >= 0):
        raise ValueError("vertices: positive lr and budget, lr_final in (0, 1], 1 <= rebuild_min <= rebuild_max, "
                         "rebuild_growth >= 1, rebuild_used in (0, 1], freeze_last >= 0")
    return v


def mesh_at(vertices: np.ndarray, tets: np.ndarray, neighbors: np.ndarray, extent: float) -> tetmesh.TetMesh:
    """A TetMesh of given arrays (the tets positive at these vertices), its hash in meta as tetmesh's."""
    v = np.asarray(vertices, np.float32)
    t, n = np.asarray(tets, np.int32), np.asarray(neighbors, np.int32)
    vol = tetmesh.signed_volumes(v, t)
    meta = {"extent": extent, "vertices": int(len(v)), "tets": int(len(t)), "builder": "moved",
            "min_volume": float(vol.min()) if len(vol) else 0.0, "sha256": tetmesh.arrays_sha256(v, t, n)}
    return tetmesh.TetMesh(v, t, n, meta)


def triangulate(positions: np.ndarray, extent: float) -> tetmesh.TetMesh:
    """tetmesh.triangulate of the inside vertices (the corners first again, so every index keeps its point)."""
    return tetmesh.triangulate(np.asarray(positions, np.float64)[refine.CORNERS:], extent)


class Motion:
    def __init__(self, fit, cfg: dict, iterations: int, log: dict):
        import torch
        self.torch, self.fit, self.cfg, self.iterations = torch, fit, cfg, iterations
        self.extent = float(fit.mesh.meta.get("extent", tetmesh.EXTENT))
        self.lr0 = cfg["lr"] * EDGE
        self.log = log.setdefault("vertices", {})
        self.log.update(lr_scaled=self.lr0, edge=EDGE, rebuilds=[], guard_undos=0, swap_reverts=0, budget_forced=0,
                        freeze=None)
        self.active = True
        self.executor = ThreadPoolExecutor(max_workers=1) if cfg["async"] else None
        self.pending = None
        self.generation = 0
        self.interval = cfg["rebuild_min"]
        self.next_at = cfg["rebuild_min"]
        self.verts = None
        self.set_vertices(fit.mesh.vertices, None)

    # --- state -------------------------------------------------------------------------------------------------

    def set_vertices(self, positions: np.ndarray, old_index: np.ndarray | None) -> None:
        """A new vertex leaf at positions, with an Adam whose moments come from the old vertex old_index[i]
        (-1: zero); None keeps nothing (a fresh start)."""
        torch = self.torch
        old_state = None
        if self.verts is not None and old_index is not None:
            old_state = self.opt.state.get(self.verts, {})
        self.verts = torch.tensor(np.asarray(positions, np.float32), device=self.fit.device, requires_grad=True)
        self.opt = torch.optim.Adam([self.verts], lr=self.lr0, eps=self.fit.recipe["adam_eps"])
        if old_state:
            idx = torch.as_tensor(np.maximum(old_index, 0), dtype=torch.long, device=self.fit.device)
            keep = torch.as_tensor(old_index >= 0, device=self.fit.device)[:, None].float()
            self.opt.state[self.verts] = {"step": old_state["step"].clone(),
                                          "exp_avg": old_state["exp_avg"][idx] * keep,
                                          "exp_avg_sq": old_state["exp_avg_sq"][idx] * keep}
        self.tets = torch.as_tensor(self.fit.mesh.tets, dtype=torch.long, device=self.fit.device)
        self.reset_anchor()

    def reset_anchor(self) -> None:
        torch = self.torch
        pos = self.verts.detach().cpu().numpy()
        budgets = refine.vertex_budgets(pos, self.fit.mesh.tets, self.cfg["budget"])
        budgets[:refine.CORNERS] = 0.0
        self.anchor = self.verts.detach().clone()
        self.budgets = torch.as_tensor(budgets, dtype=self.verts.dtype, device=self.fit.device)

    def positions(self) -> np.ndarray:
        return self.verts.detach().cpu().numpy()

    def sync(self) -> None:
        """The fit's mesh (and prepared planes) at the current positions, for tetref, the probe and snapshots."""
        m = self.fit.mesh
        self.fit.set_mesh(mesh_at(self.positions(), m.tets, m.neighbors, self.extent))

    # --- rendering and stepping ----------------------------------------------------------------------------------

    def render(self, camera: dict, params: dict, background: float = spec.BACKGROUND):
        import trainer
        return trainer.render_geom(self.verts, self.tets, params, camera, background,
                                   backend=self.fit.recipe["renderer"])

    def volumes(self, verts):
        p = verts.double()[self.tets]
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        c = p[:, 3] - p[:, 0]
        return (a * self.torch.linalg.cross(b, c)).sum(-1) / 6.0

    def step(self, it: int) -> None:
        """Adam on the vertices, projected into the budgets and the cube, undone if a tet would not stay positive;
        then any rebuild that is due is asked for, and one that is done is swapped in."""
        torch = self.torch
        if self.verts.grad is not None:
            self.verts.grad[:refine.CORNERS] = 0
            for g in self.opt.param_groups:
                g["lr"] = self.lr0 * self.cfg["lr_final"] ** (it / self.iterations)
            prev = self.verts.detach().clone()
            self.opt.step()
            force = False
            with torch.no_grad():
                delta = self.verts - self.anchor
                norm = delta.norm(dim=1)
                factor = torch.where(norm > self.budgets, self.budgets / norm.clamp_min(1e-30), torch.ones_like(norm))
                self.verts.copy_(self.anchor + delta * factor[:, None])
                self.verts.clamp_(-self.extent + INSIDE, self.extent - INSIDE)
                self.verts[:refine.CORNERS] = self.anchor[:refine.CORNERS]
                if (self.volumes(self.verts) <= 0).any():
                    self.verts.copy_(prev)
                    self.log["guard_undos"] += 1
                    force = True
                movable = self.budgets > 0
                used = ((self.verts - self.anchor).norm(dim=1) >= 0.99 * self.budgets) & movable
                if movable.any() and float(used.float().sum() / movable.float().sum()) >= self.cfg["rebuild_used"]:
                    if not force:
                        self.log["budget_forced"] += 1
                    force = True
            self.opt.zero_grad(set_to_none=True)
            if force or it + 1 >= self.next_at:
                self.request(it + 1)
        self.poll(it + 1)

    # --- rebuilds ------------------------------------------------------------------------------------------------

    def request(self, it: int) -> None:
        if self.pending is not None:
            return
        pos = self.positions()
        t0 = time.perf_counter()
        if self.executor is None:
            result = triangulate(pos, self.extent)
            self.pending = (_Done(result), self.generation, it, pos, t0)
        else:
            self.pending = (self.executor.submit(triangulate, pos, self.extent), self.generation, it, pos, t0)

    def poll(self, it: int, wait: bool = False) -> None:
        if self.pending is None:
            return
        future, generation, asked, pos, t0 = self.pending
        if not (wait or future.done()):
            return
        new = future.result()
        self.pending = None
        if generation != self.generation:  # asked before a re-mesh: stale
            return
        self.swap(new, pos, asked, it, time.perf_counter() - t0)

    def swap(self, new: tetmesh.TetMesh, snap: np.ndarray, asked: int, it: int, seconds: float) -> None:
        now = self.positions()
        reverted = not (tetmesh.signed_volumes(now, new.tets) > 0).all()
        pos = snap if reverted else now
        if reverted:
            self.log["swap_reverts"] += 1
        old = self.fit.mesh
        index = refine.match_tets(old.tets, new.tets)
        matched = index >= 0
        if not matched.all():
            # The old tets are positive at pos too (at now by the guard; at snap, a revert's, as they were when it
            # was taken), so both the new centroids and the old mesh are taken at pos.
            cent = refine.centroids(pos, new.tets[~matched])
            located, _ = refine.locate(pos, old.tets, old.neighbors, cent)
            index[~matched] = located
        used = float(np.max(np.linalg.norm(now - self.anchor.cpu().numpy(), axis=1)
                            / np.maximum(self.budgets.cpu().numpy(), 1e-30), initial=0.0, where=self.budgets.cpu().numpy() > 0))
        self.fit.set_mesh(mesh_at(pos, new.tets, new.neighbors, self.extent))
        self.fit.remap(index, footprint=np.where(matched, 1.0, 0.5), moments="zero")
        self.set_vertices(pos, np.arange(len(pos)))
        self.interval = min(self.cfg["rebuild_max"], max(1, int(round(self.interval * self.cfg["rebuild_growth"]))))
        self.next_at = it + self.interval
        # applied - asked: how many steps the vertices took on the old topology while Qhull ran, the real cadence.
        self.log["rebuilds"].append({"asked": asked, "applied": it, "lag_iterations": it - asked, "seconds": seconds,
                                     "tets": int(len(new.tets)),
                                     "matched": float(matched.mean()) if len(matched) else 1.0,
                                     "reverted": bool(reverted), "budget_used_max": used})

    def rebuild_now(self, it: int) -> None:
        """Waits for any rebuild in flight (dropped: it is of older positions) and swaps in one of the positions
        as they are now."""
        if self.pending is not None:
            self.pending[0].result()
            self.pending = None
        self.request(it)
        self.poll(it, wait=True)

    def after_remesh(self, kept_old: np.ndarray, added: int, it: int) -> None:
        """After refine's re-mesh at iteration it: vertices are the corners, the kept old ones (kept_old, their old
        indices) and the added ones; moments follow the kept ones, the added start at zero; a rebuild in flight is
        dropped when it lands (it is of the old vertex set), and rebuilds start again at rebuild_min."""
        self.generation += 1
        old_index = np.concatenate([np.arange(refine.CORNERS), kept_old, np.full(added, -1)]).astype(np.int64)
        self.set_vertices(self.fit.mesh.vertices, old_index)
        self.interval = self.cfg["rebuild_min"]
        self.next_at = it + self.interval

    def freeze(self, it: int) -> None:
        self.rebuild_now(it)
        self.active = False
        self.log["freeze"] = {"iteration": it, "tets": int(len(self.fit.mesh.tets))}
        self.close()

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None


class _Done:
    def __init__(self, value):
        self.value = value

    def done(self) -> bool:
        return True

    def result(self):
        return self.value
