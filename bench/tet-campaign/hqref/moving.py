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
    # After refine-move-lego (Book, 2026-11-21; MOVING.md "After refine-move"). As built, "all": an inverting step is
    # undone for every vertex, and a swap whose new tets invert at the current positions reverts every vertex to
    # the request's. "local": only the vertices of the inverted tets go back (to the step's start, or to the
    # request's positions), then the check again, up to LOCAL_ROUNDS times before the whole undo or revert.
    "guard": "all",
    "revert": "all",
    # While a rebuild is in flight, each vertex kept within this fraction of its budget of where the request took
    # it (1: no limit, as built), so the positions at the swap stay near the triangulated ones.
    "pending_budget": 1.0,
    # A swap waits at least this many iterations after its request: 0 on the card; on the CPU ball, where Qhull
    # returns in a step, it stands in for lego's lag (median 54 on refine-move-lego).
    "lag_min": 0,
    # Degenerate tets count as inverted (Book, 2026-11-22, after refine-jit-move2-r2-lego's NaN): in the step guard
    # and the swap check, a tet that becomes degenerate (volume under SLIVER times the anchor's median, or smallest
    # height under HEIGHT_FLOOR times its median) is treated as an inverted one; a tet already degenerate where the
    # step (or the triangulation) started is not.
    "degenerate": False,
    # Which tets "degenerate" exempts (Book, 2026-11-22, after refine-jit-move3-lego stopped at 23346 on a tet of
    # height 1.26e-10): "prev", as built, exempts a tet degenerate where the step started, so a tet that once fell
    # under a floor (a Qhull sliver, or the floors moving at a swap) could be squeezed on without limit; "anchor"
    # exempts only the tets degenerate where the last swap left them, and no tet may go under H_HARD (an absolute
    # height, a hundred times float32's face-orientation limit) unless it was already there, and then not lower.
    "degenerate_rule": "prev",
    # How render_geom orients the face normals: "sign", as tetref (by the sign of the opposite vertex's offset, which
    # float32 cannot resolve under a height of about 1e-8: a flipped face, an infinite segment, 0 x inf in the
    # backward), or "index", from the tet's stored positive orientation (exact for any non-inverted tet).
    "orient": "sign",
}
INSIDE = 1e-4  # how far inside the cube's faces a vertex is kept
LOCAL_ROUNDS = 8
SAMPLE_EVERY = 50  # steps between samples of the share of vertices at their budget
TINY = 1e-3  # a budget under this times the median is a sliver's: the vertex is all but pinned
SLIVER = 1e-6  # a tet whose volume is under this times the median is a sliver (logged after re-meshes and swaps)
H_HARD = 1e-6  # with degenerate_rule "anchor": no tet may be moved under this height (cube units)
SHAPE_CHUNK = 1 << 20  # tets a pass of shapes(), to bound its float64 temporaries
HEIGHT_FLOOR = 1e-3  # with "degenerate", a smallest height under this times the median is degenerate too


def degenerate_np(vertices: np.ndarray, tets: np.ndarray, vol_floor: float, h_floor: float) -> np.ndarray:
    """[T] bool, as Motion.degenerate_mask, in numpy float64."""
    p64 = np.asarray(vertices, np.float64)
    vol = np.abs(tetmesh.signed_volumes(p64, tets))
    hmin = refine.tet_heights(p64, tets).min(axis=1)
    return (vol < vol_floor) | (hmin < h_floor)


def slivers(vertices: np.ndarray, tets: np.ndarray) -> int:
    """How many tets have a volume under SLIVER times the median (Book, 2026-11-21: what the budget cannot
    protect, since all four of a sliver's vertices may move)."""
    if len(tets) == 0:
        return 0
    vol = np.abs(tetmesh.signed_volumes(np.asarray(vertices, np.float64), tets))
    return int((vol < SLIVER * np.median(vol)).sum())


def merged(overrides: dict | None) -> dict | None:
    if overrides is None:
        return None
    bad = set(overrides) - set(VERTICES)
    if bad:
        raise ValueError(f"unknown vertices fields: {sorted(bad)}")
    v = dict(VERTICES, **overrides)
    if not (v["lr"] > 0 and 0 < v["lr_final"] <= 1 and v["budget"] > 0 and 1 <= v["rebuild_min"] <= v["rebuild_max"]
            and v["rebuild_growth"] >= 1 and 0 < v["rebuild_used"] <= 1 and v["freeze_last"] >= 0
            and v["guard"] in ("all", "local") and v["revert"] in ("all", "local") and 0 < v["pending_budget"] <= 1
            and v["lag_min"] >= 0 and isinstance(v["degenerate"], bool)
            and v["degenerate_rule"] in ("prev", "anchor") and v["orient"] in ("sign", "index")):
        raise ValueError("vertices: positive lr and budget, lr_final in (0, 1], 1 <= rebuild_min <= rebuild_max, "
                         "rebuild_growth >= 1, rebuild_used in (0, 1], freeze_last >= 0, guard and revert all or "
                         "local, pending_budget in (0, 1], lag_min >= 0, degenerate true or false, degenerate_rule "
                         "prev or anchor, orient sign or index")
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
                        freeze=None, guard_local=0, guard_vertices=0, swap_local=0, at_budget=[], steps=0,
                        remesh_slivers=[], nonfinite_grads=0, nonfinite_steps=0,
                        seconds={"step": 0.0, "guard": 0.0, "swap": 0.0, "request": 0.0, "wait": 0.0})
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
        p64 = np.asarray(pos, np.float64)
        tets = np.asarray(self.fit.mesh.tets)
        vol = np.abs(tetmesh.signed_volumes(p64, tets))
        hmin = refine.tet_heights(p64, tets).min(axis=1)
        self.vol_floor = SLIVER * float(np.median(vol)) if len(vol) else 0.0
        self.h_floor = HEIGHT_FLOOR * float(np.median(hmin)) if len(hmin) else 0.0
        if self.cfg["degenerate"] and self.cfg["degenerate_rule"] == "anchor":
            vol_a, h_a = self.shapes(self.anchor)
            self.anchor_h = h_a
            self.anchor_degenerate = (vol_a < self.vol_floor) | (h_a < self.h_floor)
        movable = budgets > 0
        median = float(np.median(budgets[movable])) if movable.any() else 0.0
        self.tiny_share = float((budgets[movable] < TINY * median).mean()) if movable.any() else 0.0

    def positions(self) -> np.ndarray:
        """A copy: on the CPU .numpy() shares the live tensor's memory, so a request's positions would follow the
        vertices (and Qhull's thread would read them as they move); on the card .cpu() copied already."""
        return self.verts.detach().cpu().numpy().copy()

    def sync(self) -> None:
        """The fit's mesh (and prepared planes) at the current positions, for tetref, the probe and snapshots."""
        m = self.fit.mesh
        self.fit.set_mesh(mesh_at(self.positions(), m.tets, m.neighbors, self.extent))

    # --- rendering and stepping ----------------------------------------------------------------------------------

    def render(self, camera: dict, params: dict, background: float = spec.BACKGROUND):
        import trainer
        return trainer.render_geom(self.verts, self.tets, params, camera, background,
                                   backend=self.fit.recipe["renderer"], orient=self.cfg["orient"])

    def volumes(self, verts):
        p = verts.double()[self.tets]
        a = p[:, 1] - p[:, 0]
        b = p[:, 2] - p[:, 0]
        c = p[:, 3] - p[:, 0]
        return (a * self.torch.linalg.cross(b, c)).sum(-1) / 6.0

    def step(self, it: int) -> None:
        t_step = time.perf_counter()
        try:
            self._step(it)
        finally:
            self.log["seconds"]["step"] += time.perf_counter() - t_step

    def _step(self, it: int) -> None:
        """Adam on the vertices, projected into the budgets and the cube, undone if a tet would not stay positive;
        then any rebuild that is due is asked for, and one that is done is swapped in."""
        torch = self.torch
        if self.verts.grad is not None:
            self.verts.grad[:refine.CORNERS] = 0
            # A vertex whose gradient is not finite takes no gradient this step (refine-jit-move2-lego, a33f559:
            # the depth test, which no NaN passes, failed at 8543 with every vertex inside the cube; an infinite
            # gradient makes Adam's step NaN, and the inversion guard's volume test passes NaN).
            bad = ~torch.isfinite(self.verts.grad).all(dim=1)
            if bad.any():
                self.verts.grad[bad] = 0
                self.log["nonfinite_grads"] += int(bad.sum())
            for g in self.opt.param_groups:
                g["lr"] = self.lr0 * self.cfg["lr_final"] ** (it / self.iterations)
            prev = self.verts.detach().clone()
            self.opt.step()
            force = False
            with torch.no_grad():
                lost = ~torch.isfinite(self.verts).all(dim=1)
                if lost.any():  # still not finite (Adam's moments): the whole step undone, those moments zeroed
                    self.verts.copy_(prev)
                    state = self.opt.state.get(self.verts, {})
                    for k in ("exp_avg", "exp_avg_sq"):
                        if k in state:
                            state[k][lost] = 0
                    self.log["nonfinite_steps"] += 1
                    self.opt.zero_grad(set_to_none=True)
                    self.request(it + 1)
                    self.poll(it + 1)
                    return
                if (self.pending is not None and self.pending[1] == self.generation
                        and self.cfg["pending_budget"] < 1):
                    # A rebuild of this vertex set in flight: a ball about the request's positions, inside the
                    # anchor's (its radius at most the budget left there), so one projection meets both.
                    left = self.budgets - (self.pending_snap - self.anchor).norm(dim=1)
                    self.project(self.pending_snap, self.torch.minimum(self.cfg["pending_budget"] * self.budgets,
                                                                       left.clamp_min(0)))
                else:
                    self.project(self.anchor, self.budgets)
                self.verts.clamp_(-self.extent + INSIDE, self.extent - INSIDE)
                self.verts[:refine.CORNERS] = self.anchor[:refine.CORNERS]
                t_guard = time.perf_counter()
                force = self.guard(prev)
                self.log["seconds"]["guard"] += time.perf_counter() - t_guard
                movable = self.budgets > 0
                used = ((self.verts - self.anchor).norm(dim=1) >= 0.99 * self.budgets) & movable
                share = float(used.float().sum() / movable.float().sum()) if movable.any() else 0.0
                if self.log["steps"] % SAMPLE_EVERY == 0:
                    self.log["at_budget"].append([it, share, self.tiny_share])
                self.log["steps"] += 1
                if movable.any() and share >= self.cfg["rebuild_used"]:
                    if not force:
                        self.log["budget_forced"] += 1
                    force = True
            self.opt.zero_grad(set_to_none=True)
            if force or it + 1 >= self.next_at:
                self.request(it + 1)
        self.poll(it + 1)

    def project(self, centre, radius) -> None:
        """The vertices into balls of radius [V] about centre [V, 3]."""
        delta = self.verts - centre
        norm = delta.norm(dim=1)
        factor = self.torch.where(norm > radius, radius / norm.clamp_min(1e-30), self.torch.ones_like(norm))
        self.verts.copy_(centre + delta * factor[:, None])

    def shapes(self, verts):
        """(|volume| [T], smallest height [T]) in float64, SHAPE_CHUNK tets a pass."""
        torch = self.torch
        vols, hs = [], []
        for lo in range(0, len(self.tets), SHAPE_CHUNK):
            p = verts.double()[self.tets[lo:lo + SHAPE_CHUNK]]
            vol = ((p[:, 1] - p[:, 0]) * torch.linalg.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])).sum(-1).abs() / 6.0
            area = torch.zeros(len(p), dtype=torch.float64, device=p.device)
            for i in range(4):
                a, b, c = (p[:, j] for j in range(4) if j != i)
                area = torch.maximum(area, 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=-1))
            vols.append(vol)
            hs.append(3.0 * vol / area.clamp_min(1e-300))
        if not vols:
            empty = torch.zeros(0, dtype=torch.float64, device=verts.device)
            return empty, empty
        return torch.cat(vols), torch.cat(hs)

    def degenerate_mask(self, verts):
        """[T] bool: tets under the volume floor or with a smallest height under the height floor (float64)."""
        vol, hmin = self.shapes(verts)
        return (vol < self.vol_floor) | (hmin < self.h_floor)

    def guard(self, prev) -> bool:
        """No tet may go non-positive: with guard "all" any inverted tet undoes the whole step; with "local" the
        vertices of the inverted tets go back to prev, then again, up to LOCAL_ROUNDS times before the whole undo.
        True when the whole step was undone (a rebuild is then asked for)."""
        torch = self.torch
        degenerate = self.cfg["degenerate"]
        anchored = degenerate and self.cfg["degenerate_rule"] == "anchor"
        was = self.degenerate_mask(prev) if degenerate and not anchored else None

        def failing():
            out = ~(self.volumes(self.verts) > 0)  # NaN fails too
            if anchored:
                vol, h = self.shapes(self.verts)
                now = (vol < self.vol_floor) | (h < self.h_floor)
                out |= (now & ~self.anchor_degenerate) | ((h < H_HARD) & (h < self.anchor_h))
            elif degenerate:
                out |= self.degenerate_mask(self.verts) & ~was
            return out
        bad = failing()
        if not bad.any():
            return False
        if self.cfg["guard"] == "local":
            back = torch.zeros(len(self.verts), dtype=torch.bool, device=self.verts.device)
            for _ in range(LOCAL_ROUNDS):
                vs = self.tets[bad].reshape(-1)
                back[vs] = True
                self.verts[vs] = prev[vs]
                bad = failing()
                if not bad.any():
                    self.log["guard_local"] += 1
                    self.log["guard_vertices"] += int(back.sum())
                    return False
        self.verts.copy_(prev)
        self.log["guard_undos"] += 1
        return True

    # --- rebuilds ------------------------------------------------------------------------------------------------

    def request(self, it: int) -> None:
        if self.pending is not None:
            return
        t_req = time.perf_counter()
        pos = self.positions()
        self.pending_snap = self.torch.tensor(pos, device=self.fit.device)
        t0 = time.perf_counter()
        if self.executor is None:
            result = triangulate(pos, self.extent)
            self.pending = (_Done(result), self.generation, it, pos, t0)
        else:
            self.pending = (self.executor.submit(triangulate, pos, self.extent), self.generation, it, pos, t0)
        self.log["seconds"]["request"] += time.perf_counter() - t_req

    def poll(self, it: int, wait: bool = False) -> None:
        if self.pending is None:
            return
        future, generation, asked, pos, t0 = self.pending
        if not (wait or (future.done() and it >= asked + self.cfg["lag_min"])):
            return
        t_wait = time.perf_counter()
        new = future.result()
        self.log["seconds"]["wait"] += time.perf_counter() - t_wait
        self.pending = None
        if generation != self.generation:  # asked before a re-mesh: stale
            return
        t_swap = time.perf_counter()
        self.swap(new, pos, asked, it, time.perf_counter() - t0)
        self.log["seconds"]["swap"] += time.perf_counter() - t_swap

    def swap(self, new: tetmesh.TetMesh, snap: np.ndarray, asked: int, it: int, seconds: float) -> None:
        """The new tets (Delaunay at snap, the request's positions) at the positions now if all are positive there;
        else, with revert "local", now with the vertices of the inverted tets back at snap, repeated up to
        LOCAL_ROUNDS times; else (or if that does not clear them) every vertex at snap (a revert)."""
        now = self.positions()
        if self.cfg["degenerate"]:
            floors = (self.vol_floor, self.h_floor)
            was = degenerate_np(snap, new.tets, *floors)
            hard = self.cfg["degenerate_rule"] == "anchor"
            h_snap = refine.tet_heights(np.asarray(snap, np.float64), new.tets).min(axis=1) if hard else None

            def failing(at):
                out = ~(tetmesh.signed_volumes(at, new.tets) > 0) | (degenerate_np(at, new.tets, *floors) & ~was)
                if hard:
                    h = refine.tet_heights(np.asarray(at, np.float64), new.tets).min(axis=1)
                    out |= (h < H_HARD) & (h < h_snap)
                return out
        else:
            def failing(at):
                return ~(tetmesh.signed_volumes(at, new.tets) > 0)
        bad = failing(now)
        inverted = int(bad.sum())
        pos, back, local = now, np.zeros(len(now), bool), False
        if inverted and self.cfg["revert"] == "local":
            pos = now.copy()
            for _ in range(LOCAL_ROUNDS):
                vs = np.unique(new.tets[bad])
                back[vs] = True
                pos[vs] = snap[vs]
                bad = failing(pos)
                if not bad.any():
                    break
            local = not bad.any()
        reverted = bool(inverted) and not local
        if reverted:
            pos, back = snap, np.ones(len(now), bool)
            self.log["swap_reverts"] += 1
        elif local:
            self.log["swap_local"] += 1
        old = self.fit.mesh
        index = refine.match_tets(old.tets, new.tets)
        matched = index >= 0
        if not matched.all():
            # The old tets are positive at now (the guard) and at snap (as they were when it was taken), so at pos
            # when it is either; a local revert mixes the two, and where that leaves an old tet non-positive the
            # transfer is taken at now instead.
            geo = pos
            if local and not (tetmesh.signed_volumes(pos, old.tets) > 0).all():
                geo = now
            cent = refine.centroids(geo, new.tets[~matched])
            located, _ = refine.locate(geo, old.tets, old.neighbors, cent)
            index[~matched] = located
        used = float(np.max(np.linalg.norm(now - self.anchor.cpu().numpy(), axis=1)
                            / np.maximum(self.budgets.cpu().numpy(), 1e-30), initial=0.0, where=self.budgets.cpu().numpy() > 0))
        moved = np.linalg.norm(now - snap, axis=1)  # the motion made while Qhull ran
        lost = np.linalg.norm(now - pos, axis=1)  # the part of it the swap threw away
        self.fit.set_mesh(mesh_at(pos, new.tets, new.neighbors, self.extent))
        self.fit.remap(index, footprint=np.where(matched, 1.0, 0.5), moments="zero")
        self.set_vertices(pos, np.arange(len(pos)))
        self.interval = min(self.cfg["rebuild_max"], max(1, int(round(self.interval * self.cfg["rebuild_growth"]))))
        self.next_at = it + self.interval
        # applied - asked: how many steps the vertices took on the old topology while Qhull ran, the real cadence.
        self.log["rebuilds"].append({"asked": asked, "applied": it, "lag_iterations": it - asked, "seconds": seconds,
                                     "tets": int(len(new.tets)),
                                     "matched": float(matched.mean()) if len(matched) else 1.0,
                                     "reverted": bool(reverted), "budget_used_max": used, "inverted": inverted,
                                     "local": bool(local), "vertices_back": int(back.sum()),
                                     "moved_sum": float(moved.sum()), "lost_sum": float(lost.sum()),
                                     "moved_max": float(moved.max(initial=0.0)), "lost_max": float(lost.max(initial=0.0)),
                                     "slivers": slivers(pos, new.tets)})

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
        self.log["remesh_slivers"].append([it, slivers(self.fit.mesh.vertices, self.fit.mesh.tets),
                                           int(len(self.fit.mesh.tets))])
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
