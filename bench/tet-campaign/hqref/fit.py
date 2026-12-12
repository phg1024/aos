"""One reference fit for the high-quality sizing study: tetloop's loss, views and model format, with a
learning-rate decay, optional error-driven refinement of the mesh (refine.py) and an optional switch to corner
colour. Study code (DESIGN.md), not a gate check: no candidate runs here, only tetref.

    python3 -I fit.py --scene-dir DIR --out DIR --recipe RECIPE.json [--seconds N] [--device cuda]

RECIPE.json holds the fields of RECIPE that differ (study.py writes it). The fit:
- builds the scene's hull mesh (hull.build, the scene's own seed) at recipe "points" with "placement", or with
  "init" starts on a given mesh, from scratch or from a saved snapshot on it (Fit.load: fresh Adam);
- with density_layout "vertex", keeps a log density per vertex (vdensity.py) and renders through
  trainer.render_vertex; the cross-check and the snapshots read it through vdensity;
- trains on the train views, one a step, in tetloop's order (a permutation per pass, seeded), with tetloop's loss
  ((1 - ssim_lambda) L1 + ssim_lambda (1 - SSIM)) and Adam on the raw densities, the SH DC terms and the
  linear terms, each rate times lr_final ** (iteration / iterations): an exponential decay to lr_final of it;
- with "refine", at every refine.every iterations from refine.every to refine.until: scores the tets (score()),
  adds refine.growth less one times the points (fewer when the last stage's peak reserved memory was near
  refine.budget_mib, none past refine.max_tets), prunes vertices whose star is below refine.prune_opacity,
  re-meshes and carries density, colour and Adam's moments over (refine.remesh); renders train view
  CHECK_VIEW before and after, and records their PSNR (the transfer check), the stage's step time and peaks;
- with "corner_at", at that iteration copies each tet's SH to its four corners (spec "corner") and goes on
  in that layout, the colour moments copied with it;
- at each of "snapshots" (and at the end) writes model-<iteration>.npz (tetloop's format: tetloop.load_model and
  tetloop.evaluate read it) beside the mesh it was fitted on, mesh-<first 12 of its sha256>.npz;
- with "vertices", moves the vertices between Delaunay rebuilds (moving.Motion: step budgets, the inversion guard,
  rebuilds in a thread with exact-match transfer, the freeze for the last freeze_last iterations), rendering with
  the trainer's vertex gradients; the probe, the transfer check, the cross-check and the snapshots read the mesh
  synced to the current positions; log "vertices" holds the rebuilds, guard_undos, swap_reverts and revert_share;
- with "jitter", each step's rays pass through uniform random points of their pixels; with background "random",
  each step's photo (premultiplied()) and render are over one random grey; both in training only, each from a
  generator of its own, so the view order is unchanged;
- stops at --seconds of loop time if it gets there first, writing the last model as a snapshot marked
  "truncated" (a moving fit is frozen first, so it ends on a Delaunay mesh);
- with "stop_at", stops after that many iterations of the full run's schedule (its rates decayed for "iterations",
  its re-meshes where they fall), the model there its last snapshot: the full run's prefix, not a shorter fit.
A snapshot inside the run is the run's state at that iteration, under a rate already decayed for the full
length: not the result of a shorter fit. Every stage, snapshot and re-mesh goes to OUT/fit.json as it happens,
and the summary is printed as one JSON line. Exit status: 0 fitted, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402
import hull  # noqa: E402
import quality  # noqa: E402
import refine  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402
import vdensity  # noqa: E402
from tetref import spec  # noqa: E402

RECIPE = {
    "iterations": 20000,
    "size": blender.SIZE,
    "lr_density": tetloop.RECIPE["lr_density"],
    "lr_sh0": tetloop.RECIPE["lr_sh0"],
    "lr_sh1": tetloop.RECIPE["lr_sh1"],
    "lr_final": 0.1,
    "adam_eps": tetloop.RECIPE["adam_eps"],
    "init_density": tetloop.RECIPE["init_density"],
    "init_color": tetloop.RECIPE["init_color"],
    "ssim_lambda": tetloop.RECIPE["ssim_lambda"],
    "seed": 0,
    "points": hull.POINTS,
    "placement": dict(hull.PLACEMENT),
    "refine": None,
    "corner_at": None,
    "snapshots": [2500, 5000, 10000],
    # The training renderer: tetref (autograd), or trainer.py's ("cuda"; "torch", its CPU twin, for tests). Every
    # score is tetref's (score.py); with another renderer the fit renders CHECK_VIEW with both every
    # crosscheck_every iterations and stops below CROSSCHECK_DB between them (a renderer defect).
    "renderer": "tetref",
    "crosscheck_every": 1000,
    # Train views held out of training (indices into the train split), for the train / held-out / test PSNR every
    # new arm reports (score.py): HOLDOUT, the same ten for all, or none.
    "holdout": [],
    # The colour layout trained (spec.COLORS): one SH set per tet ("tet") or per mesh vertex, shared by the tets
    # around it and interpolated inside each ("vertex", GENERALISE.md lever 3). corner_at switches "tet" to "corner".
    "color": "tet",
    # Moving vertices (stage 2 step 3, moving.py): None, or moving.VERTICES' fields over it. Needs a training
    # renderer with vertex gradients (cuda, or torch for tests).
    "vertices": None,
    # A smoothness penalty across shared faces (GENERALISE.md lever 2): None, or {"density": weight, "color": weight}
    # on the mean, over interior faces, of the squared difference of the two tets' raw densities and of their SH
    # (tet colour only), added to the loss.
    "tv": None,
    # Sub-pixel ray jitter (BAR.md lever 1): each training step's rays go through a uniform random point of their
    # pixel, not its centre (trainer.jittered_rays). Scores, the probe and the cross-check render the centres.
    "jitter": False,
    # The training background (BAR.md lever 2): "white", or "random": each step one grey level b, uniform in
    # [0, 1], the photo composited over it from its alpha (premultiplied()) and the model rendered over it.
    # Scores, the probe and the cross-check stay on white. Both need the trainer (renderer cuda or torch).
    "background": "white",
    # What the density parameter is (Book, 2026-11-22: no tet reached opacity 0.9 on ficus; a softplus raw density
    # moved by Adam at lr_density can barely reach the hundreds a fine opaque tet needs). "softplus": sigma =
    # softplus(param), as tetref stores it; "log": sigma = exp(param); "tau": sigma = softplus(param) / h, h the tet's
    # size (refine.tet_scale), so param is an optical thickness. Training only: the model is saved, scored and
    # rendered as tetref's softplus raw density of that sigma (Fit.raw_density).
    "density_param": "softplus",
    # At a non-finite loss or param gradient: "stop" dumps the state (dump_nonfinite) and stops; "mask" zeroes the
    # non-finite gradient rows of every param before Adam (the vertices' own are moving.py's), counts them, dumps the
    # first occurrence without stopping, and stops after MASK_STOP masked steps in a row (Book, 2026-11-22: a flat
    # tet's float32 face flip gives an infinite segment and 0 x inf in the backward; MOVING.md).
    "nonfinite": "stop",
    # Start from a fitted model instead of the hull mesh (Book, 2026-11-24, MEMO-edges.md's schedule probe): None, or
    # {"mesh": MESH.npz, "model": MODEL.npz} (a snapshot and its mesh, tet colour); the densities and colours are
    # loaded through this recipe's density_param, Adam starts fresh. No refinement, vertices or corner switch.
    "init": None,
    # Where the density lives (decision 21; vdensity.py, MEMO-edges.md lever 1): "tet", one per tet as tetref's; or
    # "vertex", a log density per mesh vertex, interpolated inside each tet (sigma log-linear along a ray), saved as
    # vdensity's model and rendered by trainer.render_vertex. "vertex" takes density_param "log" (the parameter is
    # the log density itself), the tet colour layout or (decision 23) the vertex one, the trainer, and no moving
    # vertices, tv or corner switch. With refinement, an added vertex takes the field's log density (and, with vertex
    # colour, its SH) at its point, the density demand is each tet's mean over its corners, and the probe, the
    # opacity and the placement read the field (Fit.density_params, Fit.sigma).
    "density_layout": "tet",
    # Per-vertex colour's B over the vertex field (vdensity.COLOUR_TERMS): "exact" (segment_b), or the cheap "const"
    # or "mid" (Book, 2026-11-26, after the edge ball: within 0.06 dB of exact). A snapshot's recipe carries it, and
    # score.py renders the model under it (vdensity.colour_term).
    "colour_term": "exact",
    # Stop after this many iterations (Book, 2026-11-26: the vcol arm's first 10k on a night's card): None, or an
    # iteration inside the run. The schedule stays the full run's (lr_scale over "iterations", refine's stages), so
    # the last snapshot is the full run's state there, comparable with its snapshot at that iteration.
    "stop_at": None,
}
MASK_STOP = 50
PROFILE_EVERY = 50  # every this many steps, one synchronized: its render, backward, Adam and vertex step timed
# Every tenth train view, from the sixth: r_5, r_15, ..., r_95 of NeRF synthetic's 100.
HOLDOUT = list(range(5, 100, 10))
RENDERERS = ("tetref", "cuda", "torch")
CROSSCHECK_DB = 60.0
# A warning, not a stop (Book, 2026-11-24, after move5's drift): fixed-vertex logd runs dipped to 77 at their lowest.
# fit.json and the run's summary carry the lowest cross-check, and the first one under this is a warning.
CROSSCHECK_WARN_DB = 75.0
REFINE = {
    "every": 1500,
    "until": 9000,
    "growth": 1.4,
    # True: a re-mesh may make up what the budget held earlier ones under growth (refine.growth_credit), still under
    # budget / peak. Drums's vcol-10k (2026-11-26): stage 0's peak, 6876 MiB reserved with 2.2 times stage 1's hits
    # (the empty space re-mesh 1 prunes), held re-mesh 1 to 1.105 when stage 1 then peaked at 4116.
    "growth_credit": False,
    "budget_mib": 6800,
    "max_tets": 10_000_000,
    "prune_opacity": 1.0 / 255.0,
    # The score's two parts, each over its mean: the probe's error mass (visible tets) and the training gradient
    # on the raw density, accumulated over the stage's iterations (tets a ray crosses whose density should change,
    # transparent ones included); grad_weight is the second's weight. grad_sign "more" accumulates only the part
    # asking for more density, max(0, -d loss / d density) each iteration (density_demand); "abs" accumulated
    # |d loss / d density|, which put a quarter of lego's smoke points in empty space (Book, 2026-11-19): over a
    # white background a transparent grey tet's gradient asks for less density, which it already nearly has.
    "grad_weight": 1.0,
    "grad_sign": "more",
    "score_views": 100,
    "dirichlet": 2.0,
    # Adam's moments of a split tet (Fit.remap): zeroed (3DGS's new Gaussians), scaled to its footprint, or copied.
    # On the CPU ball (test_hqref, 40 px, 150 points refined to about 6k tets, 480 iterations) copied moments
    # trailed a fixed 600-point mesh by 1.5 dB test, scaled ones tied it, zeroed ones led it by 1.2 dB.
    "moments": "zero",
    # Arm 2 (Book, 2026-11-24; place.py): "score" "sum" is the probe as above; "consistent" takes, per tet, the
    # score_quantile of its per-view mean error over the views that see it (at least place.MIN_VIEWS), times its
    # total weight, so error in a few views no longer outweighs error in all. "place" "dirichlet" draws each new
    # point at random in its tet (dirichlet above); "error" puts it where the score views' error rays end in it.
    "score": "sum",
    "score_quantile": 0.5,
    "place": "dirichlet",
}
CHECK_VIEW = 0  # a fitted view whatever the holdout: HOLDOUT starts at 5
GROWTH_BLOCKED = 1.05
FORMAT = "aos-ch13-hqref-fit-1"


def merged(overrides: dict) -> dict:
    """RECIPE with overrides; refine, when given, over REFINE. Unknown keys are refused."""
    unknown = set(overrides) - set(RECIPE)
    if unknown:
        raise ValueError(f"unknown recipe fields: {sorted(unknown)}")
    recipe = json.loads(json.dumps(dict(RECIPE, **overrides)))
    import moving
    recipe["vertices"] = moving.merged(recipe["vertices"])
    if recipe["refine"] is not None:
        bad = set(recipe["refine"]) - set(REFINE)
        if bad:
            raise ValueError(f"unknown refine fields: {sorted(bad)}")
        recipe["refine"] = dict(REFINE, **recipe["refine"])
    check(recipe)
    return recipe


def check(recipe: dict) -> None:
    its = recipe["iterations"]
    if its < 1 or not 0 < recipe["lr_final"] <= 1:
        raise ValueError("iterations must be positive and lr_final in (0, 1]")
    if any(not 0 < s < its for s in recipe["snapshots"]):
        raise ValueError("snapshots must lie inside the run")
    r = recipe["refine"]
    if r is not None and not (0 < r["every"] <= r["until"] < its and r["growth"] >= 1 and r["budget_mib"] > 0):
        raise ValueError("refine: 0 < every <= until < iterations, growth >= 1, budget positive")
    if r is not None and not isinstance(r["growth_credit"], bool):
        raise ValueError("refine: growth_credit is true or false")
    if r is not None and r["grad_sign"] not in ("more", "abs"):
        raise ValueError("refine: grad_sign is more or abs")
    if r is not None and (r["score"] not in ("sum", "consistent") or r["place"] not in ("dirichlet", "error")
                          or not 0.0 <= r["score_quantile"] <= 1.0):
        raise ValueError("refine: score is sum or consistent, place dirichlet or error, score_quantile in [0, 1]")
    tv = recipe["tv"]
    if tv is not None and (set(tv) != {"density", "color"} or min(tv.values()) < 0):
        raise ValueError("tv: {\"density\": weight, \"color\": weight}, both at least 0")
    if len(set(recipe["holdout"])) != len(recipe["holdout"]) or any(i < 0 for i in recipe["holdout"]):
        raise ValueError("holdout: distinct view indices")
    if recipe["renderer"] not in RENDERERS or recipe["crosscheck_every"] < 1:
        raise ValueError(f"renderer is one of {RENDERERS}; crosscheck_every positive")
    if recipe["vertices"] is not None and recipe["renderer"] == "tetref":
        raise ValueError("moving vertices need the trainer's vertex gradients: renderer cuda (or torch)")
    if recipe["vertices"] is not None and recipe["vertices"]["freeze_last"] >= its:
        raise ValueError("vertices: freeze_last must leave some iterations to move in")
    if recipe["nonfinite"] not in ("stop", "mask"):
        raise ValueError("nonfinite is stop or mask")
    if recipe["density_param"] not in ("softplus", "log", "tau"):
        raise ValueError("density_param is softplus, log or tau")
    # Book's review of 3be806b: Motion.sync re-measures the tets' sizes without rescaling tau, so sigma would jump at
    # every sync; and tv_penalty acts on the density parameter, which is log sigma or tau under the others.
    if recipe["density_param"] == "tau" and recipe["vertices"] is not None:
        raise ValueError("density_param tau does not take moving vertices (sync would rescale sigma)")
    if recipe["density_param"] != "softplus" and recipe["tv"] is not None:
        raise ValueError("tv acts on the softplus density parameter only")
    if not isinstance(recipe["jitter"], bool) or recipe["background"] not in ("white", "random"):
        raise ValueError("jitter is true or false; background is white or random")
    if (recipe["jitter"] or recipe["background"] != "white") and recipe["renderer"] == "tetref":
        raise ValueError("jitter and a random background need the trainer: renderer cuda (or torch)")
    if recipe["color"] not in ("tet", "vertex"):
        raise ValueError("color is tet or vertex (corner_at switches tet to corner)")
    c = recipe["corner_at"]
    if c is not None and recipe["color"] != "tet":
        raise ValueError("corner_at switches the tet layout only")
    if c is not None and not (0 < c < its and (r is None or c >= r["until"])):
        raise ValueError("corner_at must lie inside the run, after the last re-mesh")
    init = recipe["init"]
    if init is not None and (not isinstance(init, dict) or "mesh" not in init or not set(init) <= {"mesh", "model"}
                             or r is not None or recipe["vertices"] is not None or c is not None
                             or recipe["color"] != "tet"):
        raise ValueError("init: {\"mesh\": path[, \"model\": path]}, without refine, vertices or corner_at, tet "
                         "colour")
    if recipe["density_layout"] not in ("tet", "vertex"):
        raise ValueError("density_layout is tet or vertex")
    if recipe["density_layout"] == "vertex" and (
            recipe["density_param"] != "log" or recipe["renderer"] == "tetref"
            or recipe["vertices"] is not None or recipe["tv"] is not None or c is not None):
        raise ValueError("density_layout vertex: density_param log, the trainer (cuda or torch), and no vertices, tv "
                         "or corner_at (colour tet, or vertex: decision 23)")
    import vdensity
    if recipe["colour_term"] not in vdensity.COLOUR_TERMS:
        raise ValueError(f"colour_term is one of {vdensity.COLOUR_TERMS}")
    if recipe["colour_term"] != "exact" and (recipe["density_layout"] != "vertex" or recipe["color"] != "vertex"):
        raise ValueError("a cheap colour_term is per-vertex colour's over the vertex field (density_layout vertex, "
                         "color vertex)")
    stop = recipe["stop_at"]
    if stop is not None and (isinstance(stop, bool) or not isinstance(stop, int) or not 0 < stop < its
                             or recipe["vertices"] is not None):
        raise ValueError("stop_at: None, or an iteration inside the run (without moving vertices)")


def refine_at(recipe: dict) -> list:
    r = recipe["refine"]
    return [] if r is None else list(range(r["every"], r["until"] + 1, r["every"]))


def lr_scale(recipe: dict, it: int) -> float:
    return recipe["lr_final"] ** (it / recipe["iterations"])


def combine_scores(probe: np.ndarray, grad: np.ndarray, grad_weight: float) -> np.ndarray:
    """probe / mean(probe) + grad_weight grad / mean(grad), a mean of zero contributing nothing."""
    out = np.zeros(len(probe))
    for part, w in ((np.asarray(probe, np.float64), 1.0), (np.asarray(grad, np.float64), grad_weight)):
        m = part.mean() if len(part) else 0.0
        if m > 0 and w > 0:
            out += w * part / m
    return out


def density_demand(grad, sign: str):
    """What one iteration adds to a tet's density score from the gradient on its raw density: max(0, -grad), the
    demand for more density ("more"), or |grad| ("abs")."""
    if sign == "more":
        return (-grad).clamp_min(0.0)
    if sign == "abs":
        return grad.abs()
    raise ValueError(f"grad_sign is more or abs, not {sign!r}")


def face_pairs(neighbors: np.ndarray) -> np.ndarray:
    """[F, 2]: each interior face once, as the two tets that share it (t < its neighbour)."""
    n = np.asarray(neighbors, np.int64)
    t = np.repeat(np.arange(len(n)), 4)
    other = n.reshape(-1)
    keep = other > t
    return np.stack([t[keep], other[keep]], 1)


def tv_penalty(params: dict, pairs, weights: dict):
    """weights["density"] mean((s_i - s_j)^2) + weights["color"] mean(|SH_i - SH_j|^2) over the face pairs; the
    colour term in the tet layout only (sh0 and sh1 per tet)."""
    i, j = pairs[:, 0], pairs[:, 1]
    d = params["density"]
    out = weights["density"] * ((d[i] - d[j]) ** 2).mean()
    if weights["color"] > 0 and params["sh0"].dim() == 3 and params["sh0"].shape[0] == len(d):
        for k in ("sh0", "sh1"):
            out = out + weights["color"] * ((params[k][i] - params[k][j]) ** 2).sum((-1, -2)).mean()
    return out


def mesh_file(out: Path, mesh: tetmesh.TetMesh) -> Path:
    path = out / f"mesh-{mesh.meta['sha256'][:12]}.npz"
    if not path.exists():
        tetmesh.save(mesh, path)
    return path


class Fit:
    """The run's state: mesh, prepared mesh, params (leaf tensors) and the optimizer."""

    def __init__(self, recipe: dict, mesh: tetmesh.TetMesh, device: str):
        import torch
        self.torch, self.recipe, self.device = torch, recipe, device
        self.color = recipe.get("color", "tet")
        self.motion = None  # moving.Motion, when the vertices move
        self.per_tet = {}  # other per-tet tensors remap() carries (the refinement's density demand)
        self.density_param = recipe.get("density_param", "softplus")
        self.density_layout = recipe.get("density_layout", "tet")
        self.h = self.h_prev = None
        self.set_mesh(mesh)
        init = tetloop.initial_params(len(mesh.tets), dict(recipe, color=self.color), len(mesh.vertices))
        if self.density_layout == "vertex":  # log sigma per vertex, at init_density
            init["density"] = np.full(len(mesh.vertices), np.log(float(recipe["init_density"])), np.float32)
        self.params = {k: torch.tensor(v, device=device, requires_grad=True) for k, v in init.items()}
        if self.density_param != "softplus" and self.density_layout == "tet":  # sigma init_density in the others too
            with torch.no_grad():
                sigma0 = torch.full((len(mesh.tets),), float(recipe["init_density"]), device=device)
                self.params["density"].copy_(self.param_of_sigma(sigma0))
        self.optimizer = self.new_optimizer()

    def set_mesh(self, mesh: tetmesh.TetMesh) -> None:
        import tetref
        torch = self.torch
        self.mesh = mesh
        if self.density_param == "tau":  # each tet's size, for sigma = softplus(param) / h
            self.h_prev = self.h
            self.h = torch.as_tensor(refine.tet_scale(mesh.vertices, mesh.tets), dtype=torch.float32,
                                     device=self.device).clamp_min(1e-12)
        self.pairs = torch.as_tensor(face_pairs(mesh.neighbors), device=self.device)
        self.prepared = tetref.prepare(torch.as_tensor(mesh.vertices, device=self.device),
                                       torch.as_tensor(mesh.tets, dtype=torch.long, device=self.device),
                                       device=self.device)

    def load(self, arrays: dict) -> None:
        """The densities and colours of a saved model (tetloop's format, tet colour) on this mesh: sigma through this
        fit's density parameter, the SH split into its DC and linear terms; a fresh optimizer."""
        import vdensity
        torch = self.torch
        kind = vdensity.layout(arrays)
        if "sh" not in arrays or len(arrays["sh"]) != len(self.mesh.tets) or (
                kind == "tet" and len(arrays["density"]) != len(self.mesh.tets)) or (
                kind == "vertex" and len(arrays[vdensity.KEY]) != len(self.mesh.vertices)):
            raise ValueError("load takes a tet-colour model of this mesh")
        if kind == "vertex" and self.density_layout != "vertex":
            raise ValueError("a per-vertex model loads into density_layout vertex only")
        with torch.no_grad():
            if self.density_layout == "vertex":  # a per-tet model becomes each vertex's mean log sigma
                field = (np.asarray(arrays[vdensity.KEY], np.float32) if kind == "vertex" else
                         vdensity.field_from_tets(self.mesh.tets, len(self.mesh.vertices), arrays["density"]))
                self.params["density"].copy_(torch.as_tensor(field, device=self.device))
            else:
                raw = torch.as_tensor(np.asarray(arrays["density"], np.float32), device=self.device)
                self.params["density"].copy_(self.param_of_sigma(torch.nn.functional.softplus(raw)))
            sh = torch.as_tensor(np.asarray(arrays["sh"], np.float32), device=self.device)
            self.params["sh0"].copy_(sh[:, :1])
            self.params["sh1"].copy_(sh[:, 1:])
        self.optimizer = self.new_optimizer()

    @staticmethod
    def softplus_inverse(y):
        import torch
        y = y.clamp_min(1e-30)
        return y + torch.log(-torch.expm1(-y))

    def sigma(self, param=None):
        """sigma [T] of the density parameter (self.params' by default), under autograd."""
        import torch
        d = self.params["density"] if param is None else param
        if self.density_layout == "vertex" and param is None:  # each tet's sigma at its centroid (the corner mean)
            import vdensity
            corners = d.clamp(-vdensity.LOG_MAX, vdensity.LOG_MAX)[self.prepared["tets"]]
            return torch.exp(corners.mean(1))
        if self.density_param == "log":
            return torch.exp(d.clamp(max=30.0))
        s = torch.nn.functional.softplus(d)
        return s / self.h if self.density_param == "tau" else s

    def param_of_sigma(self, sigma, h=None):
        if self.density_param == "log":
            return torch_log(sigma)
        if self.density_param == "tau":
            return self.softplus_inverse(sigma * (self.h if h is None else h))
        return self.softplus_inverse(sigma)

    def raw_density(self):
        """tetref's softplus raw density of sigma, what every renderer and the saved model take: the parameter itself
        when it is that ("softplus"), else softplus_inverse(sigma), under autograd."""
        if self.density_param == "softplus":
            return self.params["density"]
        return self.softplus_inverse(self.sigma())

    def render_params(self) -> dict:
        p = tetloop.render_params(self.params, self.color)
        if self.density_layout == "vertex":
            import vdensity
            del p["density"]
            p[vdensity.KEY] = self.params["density"]
            return p
        p["density"] = self.raw_density()
        return p

    def density_params(self) -> dict:
        """The model's density, detached, as a renderer takes it: {"density": raw [T]} or {vdensity.KEY: [V]}."""
        if self.density_layout == "vertex":
            return {vdensity.KEY: self.params["density"].detach()}
        return {"density": self.raw_density().detach()}

    def per_vertex(self, key: str) -> bool:
        """Whether params[key] is per mesh vertex (the vertex colour layout's SH, the vertex density layout's logs)."""
        return (key == "density" and self.density_layout == "vertex") or (key != "density" and self.color == "vertex")

    def new_optimizer(self):
        r = self.recipe
        return self.torch.optim.Adam([{"params": [self.params["density"]], "lr": r["lr_density"]},
                                      {"params": [self.params["sh0"]], "lr": r["lr_sh0"]},
                                      {"params": [self.params["sh1"]], "lr": r["lr_sh1"]}], eps=r["adam_eps"])

    def set_lr(self, scale: float) -> None:
        for group, key in zip(self.optimizer.param_groups, ("lr_density", "lr_sh0", "lr_sh1")):
            group["lr"] = self.recipe[key] * scale

    def moving(self) -> bool:
        return self.motion is not None and self.motion.active

    def sync(self) -> None:
        """The mesh and prepared planes at the vertices' current positions (a no-op when they do not move)."""
        if self.moving():
            self.motion.sync()

    def render(self, camera: dict, params: dict | None = None, fixed: bool = False,
               background: float = spec.BACKGROUND):
        """The training renderer's image; with the vertices moving, through their gradients unless fixed (the
        planes as last synced: the probe, the transfer check and the cross-check, which must not touch them).
        camera["jitter"] and another background reach the trainer only (check() refuses them with tetref)."""
        params = params or self.render_params()
        import vdensity
        if vdensity.layout(params) == "vertex":
            import trainer
            return trainer.render_vertex(self.prepared, params, camera, background, backend=self.recipe["renderer"],
                                         colour_term=self.colour_term(params))
        if self.moving() and not fixed:
            return self.motion.render(camera, params, background)
        if self.recipe["renderer"] == "tetref":
            import tetref
            if "jitter" in camera or background != spec.BACKGROUND:
                raise ValueError("tetref renders pixel centres on white")
            return tetref.render(self.prepared, params, camera)
        import trainer
        return trainer.render(self.prepared, params, camera, background, backend=self.recipe["renderer"])

    def colour_term(self, params: dict) -> str:
        """The recipe's colour term for a per-vertex-colour render; "exact" (no term) for any other, such as the
        refinement probe's per-tet colours."""
        return self.recipe.get("colour_term", "exact") if spec.color_kind(params) == "vertex" else "exact"

    def crosscheck(self, camera: dict) -> float:
        """PSNR between the training renderer's image and tetref's (vdensity.render: tetref.render itself for a per-tet
        model), of the current model at camera."""
        import vdensity
        self.sync()
        with self.torch.no_grad():
            params = self.render_params()
            a = self.render(camera, params).clamp(0, 1).double().cpu().numpy()
            b = vdensity.render(self.prepared, params, camera, colour_term=self.colour_term(params)
                                ).clamp(0, 1).double().cpu().numpy()
        return quality.psnr(a, b)

    def remap(self, index: np.ndarray, expand_corners: bool = False, footprint: np.ndarray | None = None,
              moments: str = "zero") -> None:
        """New leaf params (and Adam's moments) indexed by index along the tets; with expand_corners, the
        colours copied to the four corners as well (the switch to corner colour). footprint [T_new] is each new
        tet's size over its source tet's: a tet's gradient grows with the pixels it covers, about its size
        squared, so with moments "scaled" the first moment is multiplied by footprint^2 and the second by
        footprint^4, which keeps Adam's step m / sqrt(v) and sets the moments to the gradients the smaller tet
        will see (inherited unscaled, a split tet's second moment, its parent's, holds its steps small for
        about 1 / (1 - beta2) iterations); "zero" clears them where footprint is not 1 (3DGS's new Gaussians);
        "copy" copies them as they are."""
        torch = self.torch
        idx = None if index is None else torch.as_tensor(index, dtype=torch.long, device=self.device)
        if moments not in ("scaled", "zero", "copy"):
            raise ValueError(f"moments is scaled, zero or copy, not {moments!r}")
        f = None if footprint is None else torch.as_tensor(footprint, dtype=torch.float32, device=self.device)

        def scale(t, power: int, key: str):
            if f is None or moments == "copy" or self.per_vertex(key):
                return t
            w = (f ** power) if moments == "scaled" else (f == 1.0).float()
            return t * w.reshape(-1, *([1] * (t.dim() - 1)))

        def move(t, key: str):
            if self.per_vertex(key):  # per vertex: remap_vertices moves them
                return t.detach()
            t = t.detach()[idx] if idx is not None else t.detach()
            if expand_corners and key != "density":
                t = t[:, None].expand(-1, 4, *t.shape[1:]).contiguous()
            return t

        old_state = {k: self.optimizer.state.get(p, {}) for k, p in self.params.items()}
        new = {k: move(p, k).clone().requires_grad_(True) for k, p in self.params.items()}
        if self.density_param == "tau" and self.h_prev is not None and idx is not None:
            # the same sigma in the new tets: tau scales with each one's size against its source's
            with torch.no_grad():
                h_src = self.h_prev[idx]
                sig = torch.nn.functional.softplus(new["density"]) / h_src
                new["density"] = self.param_of_sigma(sig).detach().clone().requires_grad_(True)
        self.params = new
        if idx is not None:
            self.per_tet = {k: v[idx] for k, v in self.per_tet.items()}
        self.optimizer = self.new_optimizer()
        for k, p in self.params.items():
            st = old_state[k]
            if st:
                self.optimizer.state[p] = {"step": st["step"].clone(),
                                           "exp_avg": scale(move(st["exp_avg"], k), 2, k),
                                           "exp_avg_sq": scale(move(st["exp_avg_sq"], k), 4, k)}

    def remap_vertices(self, vmap: np.ndarray, fill: dict) -> None:
        """The per-vertex params after a re-mesh (the keys of fill: the vertex colour layout's SH, the vertex density
        layout's logs): new vertex i keeps old vertex vmap[i]'s values and moments, or, where vmap is -1, takes
        fill[key] (in order) with its moments zeroed."""
        torch = self.torch
        vm = torch.as_tensor(np.asarray(vmap), dtype=torch.long, device=self.device)
        new_rows = vm < 0
        old_state = {k: self.optimizer.state.get(p, {}) for k, p in self.params.items()}
        params = dict(self.params)
        for k in fill:
            t = self.params[k].detach()[vm.clamp(min=0)].clone()
            t[new_rows] = torch.as_tensor(np.asarray(fill[k]), dtype=t.dtype, device=self.device)
            params[k] = t.requires_grad_(True)
        self.params = params
        self.optimizer = self.new_optimizer()
        for k, p in self.params.items():
            st = old_state[k]
            if not st:
                continue
            if k not in fill:
                self.optimizer.state[p] = st
                continue
            keep = (~new_rows).to(p.dtype).reshape(-1, *([1] * (p.dim() - 1)))
            self.optimizer.state[p] = {"step": st["step"].clone(),
                                       "exp_avg": st["exp_avg"][vm.clamp(min=0)] * keep,
                                       "exp_avg_sq": st["exp_avg_sq"][vm.clamp(min=0)] * keep}

    def to_numpy(self) -> dict:
        return {k: v.detach().cpu().numpy() for k, v in self.render_params().items()}


def score(fit: Fit, train, images, views: list, gen_grad: np.ndarray, grad_weight: float) -> tuple:
    """(score [T], probe [T]): per tet, its visibility-weighted error over views, from one probe render per
    view: the model's densities with every colour grey 0.5 (SH all zero, so nothing clamps); the loss
    sum_p e_p mean_c(probe_p) with e_p the model's own per-pixel L1 error (detached); its gradient on the
    probe's DC terms is C0 sum_p e_p w_tp per channel, non-negative. Combined with gen_grad (combine_scores)."""
    torch = fit.torch
    T = len(fit.mesh.tets)
    density = fit.density_params()
    probe_total = torch.zeros(T, dtype=torch.float64, device=fit.device)
    for i in views:
        cam = tetloop.camera(train, i)
        with torch.no_grad():
            err = (fit.render(cam, fixed=True) - images[i]).abs().mean(-1, keepdim=True)
        probe = torch.zeros((T, 4, 3), device=fit.device, requires_grad=True)
        img = fit.render(cam, dict(density, sh=probe), fixed=True)
        (err * img).mean(-1).sum().backward()
        probe_total += probe.grad[:, 0, :].sum(-1).double().clamp_min(0.0)
        probe = img = err = None  # not held (with probe.grad) through the next view's renders
    probe_np = probe_total.cpu().numpy()
    return combine_scores(probe_np, gen_grad, grad_weight), probe_np


# The card memory the guard counts beyond torch's reserved pool (the CUDA context, the extension, cuBLAS): measured
# per run from NVML (ProcessMemory) when the run is given a guard (study's --limit-mib, fit.py --guard-mib); this when
# NVML can't be read (study.CONTEXT_MIB's campaign GPU measurement; the second GPU holds at least 404, ship's r2 on 8bca348).
OVERHEAD_FALLBACK_MIB = 232
GUARD_MARGIN_MIB = 168  # study.BUDGET_MARGIN_MIB: a stage that meets its projection, and reserved's block rounding
OVERHEAD_EVERY = 500  # iterations between NVML samples (and one after each stage's fresh_stage_memory)


class ProcessMemory:
    """This process's card memory beyond torch's reserved pool, as the guard sees it: NVML's usedGpuMemory for our pid
    on the card CUDA_VISIBLE_DEVICES names (memcap.Nvml, study's own reader), less torch.cuda.memory_reserved(). The
    re-mesh budget then caps a stage so that its projected reserved plus the largest overhead seen stays
    GUARD_MARGIN_MIB under the guard (Book, 2026-11-26: ship r2 on the second GPU crossed 8000 with reserved capped at a
    7600 projection, against 232 MiB of overhead measured on the campaign GPU)."""

    def __init__(self, nvml=None, handle=None, reserved=None, pid=None):
        self.nvml, self.handle = nvml, handle
        self.reserved = reserved
        self.pid = os.getpid() if pid is None else pid
        self.samples, self.max_mib, self.errors = 0, None, []
        self.window_max_mib = None

    @classmethod
    def open(cls) -> "ProcessMemory":
        import torch
        reserved = lambda: torch.cuda.memory_reserved() / 2 ** 20  # noqa: E731
        try:
            import memcap
            nvml = memcap.Nvml()
            return cls(nvml, nvml.card(os.environ.get("CUDA_VISIBLE_DEVICES", "")), reserved)
        except Exception as e:  # noqa: BLE001 - no NVML: the fallback, and the record says why
            m = cls(None, None, reserved)
            m.errors.append(f"{type(e).__name__}: {e}")
            return m

    def sample(self) -> float | None:
        """The overhead now in MiB (and the max so far updated), or None when NVML gives none for our pid."""
        used = self.used_mib()
        if used is None:
            return None
        o = used - self.reserved()
        self.samples += 1
        self.max_mib = o if self.max_mib is None else max(self.max_mib, o)
        return o

    def used_mib(self) -> float | None:
        """NVML's usedGpuMemory for our pid in MiB, or None (no NVML, an error, or no entry for us)."""
        if self.nvml is None:
            return None
        try:
            used = dict(self.nvml.processes(self.handle)).get(self.pid)
        except Exception as e:  # noqa: BLE001
            if len(self.errors) < 5:
                self.errors.append(f"{type(e).__name__}: {e}")
            return None
        return None if used is None else used / 2 ** 20

    def window(self, nvml_peak_mib: float | None, reserved_peak_mib: float | None) -> None:
        """A stage's or a re-mesh's NVML peak (PeakWatch) less its torch peak reserved: never more than the largest
        overhead in that window (NVML is reserved plus the overhead at every instant), so it raises the overhead
        when the samples between iterations missed a transient (ship r3 on the second GPU, 2026-11-26)."""
        if nvml_peak_mib is None or reserved_peak_mib is None:
            return
        o = nvml_peak_mib - reserved_peak_mib
        self.window_max_mib = o if self.window_max_mib is None else max(self.window_max_mib, o)

    def overhead_mib(self) -> float:
        seen = [m for m in (self.max_mib, self.window_max_mib) if m is not None]
        return max(seen) if seen else OVERHEAD_FALLBACK_MIB

    def record(self) -> dict:
        return {"samples": self.samples, "overhead_max_mib": self.max_mib, "window_overhead_max_mib": self.window_max_mib,
                "fallback_mib": OVERHEAD_FALLBACK_MIB, "errors": self.errors}


class PeakWatch:
    """NVML's peak for our pid between take() calls, polled every interval seconds on a thread (the guard's own view
    of us at its own rate, memcap.Watch's 0.05 s), so a stage row and a re-mesh row each carry the peak the guard saw
    in that window. read() -> MiB or None (ProcessMemory.used_mib)."""

    def __init__(self, read, interval: float = 0.05):
        import threading
        self.read, self.interval = read, interval
        self.peak = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def poll(self) -> None:
        with self.lock:  # read under the lock: a poll under way when take() is called lands before it, not after
            v = self.read()
            if v is not None:
                self.peak = v if self.peak is None else max(self.peak, v)

    def run(self) -> None:
        while not self.stop.is_set():
            self.poll()
            self.stop.wait(self.interval)

    def take(self) -> float | None:
        """The peak since the last take (one poll now included), and a fresh window. Taken (and dropped) after each
        fresh_stage_memory too, so no window holds the pool from before a release against reserved peaks after it."""
        self.poll()
        with self.lock:
            p, self.peak = self.peak, None
        return p

    def start(self) -> "PeakWatch":
        self.thread.start()
        return self

    def close(self) -> None:
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join()


def guarded_budget(budget_mib: float, guard_mib: float | None, overhead_mib: float, remesh_ratio: float = 1.0) -> float:
    """The re-mesh budget in torch reserved MiB: the recipe's, and with a guard at most (guard - overhead -
    GUARD_MARGIN_MIB) / remesh_ratio. remesh_ratio (at least 1) is the largest re-mesh peak reserved seen over the
    peak of the stage it re-meshed (remesh_ratio()): a stage that another re-mesh follows is capped so that re-mesh
    fits too, and the last stage (no re-mesh after it) takes 1."""
    if guard_mib is None:
        return budget_mib
    return min(budget_mib, (guard_mib - overhead_mib - GUARD_MARGIN_MIB) / max(1.0, remesh_ratio))


def remesh_ratio(seen: float | None, remesh_peak_mib: float | None, stage_peak_mib: float | None) -> float:
    """The largest re-mesh peak reserved over the peak of the stage before it: seen (or 1), and this one's."""
    q = 1.0 if seen is None else seen
    if remesh_peak_mib and stage_peak_mib:
        q = max(q, remesh_peak_mib / stage_peak_mib)
    return q


def fresh_stage_memory() -> None:
    """Start a stage's memory measure: release the allocator's cached, unused blocks, then reset the peaks. The
    re-mesh budget (refine.growth_plan) reads a stage's peak reserved; without the release, reserved holds every
    earlier stage's high-water mark (refine-js-logd-vden-lego, 2026-11-25: 6404 MiB through stages 1 to 5 while
    allocated was 3519 to 5089, so each re-mesh took budget / 6404 = 1.28, not 1.4, and refinement ended at 5.04M)."""
    import torch
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def remesh_stage(fit: Fit, train, images, recipe: dict, stage: int, grad_acc, peak_mib: float, check_cam: dict,
                 log: dict, region: np.ndarray | None = None, budget_mib: float | None = None,
                 guard: dict | None = None) -> None:
    import torch
    r = recipe["refine"]
    t0 = time.perf_counter()
    gen = np.random.default_rng([recipe["seed"], stage])
    fitted = [v for v in range(len(train.names)) if v not in set(recipe["holdout"])]
    views = sorted(np.asarray(fitted)[gen.permutation(len(fitted))[:min(r["score_views"], len(fitted))]].tolist())
    seen = None
    if r["score"] == "consistent":
        import place
        probe, seen = place.consistent_score(fit, train, images, views, r["score_quantile"])
        s = combine_scores(probe, grad_acc.cpu().numpy(), r["grad_weight"])
    else:
        s, probe = score(fit, train, images, views, grad_acc.cpu().numpy(), r["grad_weight"])
    t_score = time.perf_counter() - t0
    mesh = fit.mesh
    sigma = fit.sigma().detach().double().cpu().numpy()
    tet_op = refine.opacity(sigma, refine.tet_scale(mesh.vertices, mesh.tets))
    inside = len(mesh.vertices) - refine.CORNERS
    budget = r["budget_mib"] if budget_mib is None else budget_mib
    held = {}
    if guard is not None:
        # The stage this plans is capped so that the re-mesh after it fits as well (guarded_budget), from the largest
        # re-mesh peak over its stage's seen so far, this one's scoring included (ship r3, 2026-11-26).
        on_card = str(fit.device).startswith("cuda")
        score_peak = torch.cuda.max_memory_reserved() / 2 ** 20 if on_card else None
        q = remesh_ratio(guard.get("remesh_ratio"), score_peak, peak_mib) if guard.get("remesh_follows") else 1.0
        budget = guarded_budget(budget, guard["guard_mib"], guard["overhead_mib"], q)
        held = {"score_peak_reserved_mib": score_peak, "remesh_ratio_used": q}
    credit = refine.growth_credit(r["growth"], [x["growth"] for x in log["remesh"]]) if r["growth_credit"] else 1.0
    plan = refine.growth_plan(inside, len(mesh.tets), peak_mib, r["growth"], budget, r["max_tets"], credit)
    picked = refine.select(s, plan["add"], gen)
    on_error = None
    if r["place"] == "error":
        import place
        added, lam, on_error = place.error_points(fit, train, images, views, picked, gen, r["dirichlet"])
    else:
        added, lam = refine.sample_in_tets(mesh.vertices, mesh.tets, picked, gen, r["dirichlet"],
                                           with_barycentrics=True)
    drop = refine.prunable(mesh.vertices, mesh.tets, tet_op, r["prune_opacity"])
    with torch.no_grad():
        before = fit.render(check_cam, fixed=True).clamp(0, 1).double().cpu().numpy()
    t1 = time.perf_counter()
    new, index, settled = refine.remesh(mesh, added, drop)
    t_mesh = time.perf_counter() - t1
    footprint = refine.tet_scale(new.vertices, new.tets) / refine.tet_scale(mesh.vertices, mesh.tets)[index]
    footprint = np.minimum(footprint, 1.0)  # a tet that grew (a pruned star) keeps its moments
    footprint[np.isclose(footprint, 1.0, rtol=1e-6)] = 1.0
    fit.set_mesh(new)
    fit.remap(index, footprint=footprint, moments=r["moments"])
    per_vertex = [k for k in fit.params if fit.per_vertex(k)]
    if per_vertex:
        # refine.remesh's vertices: the corners, the kept old ones in order, then the added ones, whose colour (and,
        # in the vertex density layout, log density, from the clamped values as the field interpolates them) is the
        # old vertices' interpolated at the barycentric coordinates each was placed at.
        kept = np.arange(refine.CORNERS, len(mesh.vertices))[~drop[refine.CORNERS:]]
        vmap = np.concatenate([np.arange(refine.CORNERS), kept, np.full(len(picked), -1)])
        corners = mesh.tets[picked]  # [k, 4] old vertex indices

        def values(k):
            v = fit_params_np(fit, k)
            return np.clip(v, -vdensity.LOG_MAX, vdensity.LOG_MAX) if k == "density" else v
        fill = {k: np.einsum("kj,kj...->k...", lam, values(k)[corners]) for k in per_vertex}
        fit.remap_vertices(vmap, fill)
    with torch.no_grad():
        after = fit.render(check_cam, fixed=True).clamp(0, 1).double().cpu().numpy()
    transparent = tet_op[picked] < 0.01 if len(picked) else np.zeros(0, bool)
    log["remesh"].append({
        "stage": stage, "views_scored": len(views), "score_seconds": t_score, "mesh_seconds": t_mesh,
        "seconds": time.perf_counter() - t0, "peak_reserved_mib_before": peak_mib,
        "points_before": inside, "added": int(len(picked)), "pruned": int(drop.sum()),
        "growth": plan["g"], "growth_reason": plan["reason"], "growth_credit": credit, "budget_mib": budget, **({} if guard is None else guard), **held,
        "density_demand_sum": float(grad_acc.sum()),
        # The budget held this stage under GROWTH_BLOCKED: refine-corner-lego's 4000 MiB against its first stage's
        # 4792 never grew at all (Book, 2026-11-20); fit.json's "warnings" says so too.
        "growth_blocked": plan["g"] < GROWTH_BLOCKED,
        "points_after": len(new.vertices) - refine.CORNERS, "tets_before": int(len(mesh.tets)),
        "tets_after": int(len(new.tets)), "located": settled,
        "added_in_transparent_tets": int(transparent.sum()),
        # Outside the visual hull no structure can be: points there are wasted (or seed floaters).
        **({} if region is None else outside_hull(region, added, transparent)),
        # combine_scores gives the probe's part a sum of T (its mean is one), so this is the probe's share.
        "probe_share_of_score": float(len(s) / s.sum()) if probe.mean() > 0 and s.sum() > 0 else 0.0,
        "check_view": train.names[CHECK_VIEW], "check_psnr": quality.psnr(after, before),
        "mesh_sha256": new.meta["sha256"],
        **({} if seen is None else {"seen_views_median": float(np.median(seen)) if len(seen) else 0.0,
                                    "scored_tets_share": float((probe > 0).mean()) if len(probe) else 0.0}),
        **({} if on_error is None else {"placed_on_error": float(on_error.mean()) if len(on_error) else 0.0})})
    if plan["g"] < GROWTH_BLOCKED:
        log.setdefault("warnings", []).append(
            f"re-mesh {stage}: growth {plan['g']:.3f} ({plan['reason']}): peak {peak_mib:.0f} MiB against a budget of "
            f"{budget:.0f} MiB")
    np.save(fit_out(log) / f"added-{stage}.npy", added.astype(np.float32))
    np.save(fit_out(log) / f"added-{stage}-transparent.npy", transparent)
    kept = np.arange(refine.CORNERS, len(mesh.vertices))[~drop[refine.CORNERS:]]
    return kept, int(len(picked))


def fit_params_np(fit: Fit, key: str) -> np.ndarray:
    return fit.params[key].detach().cpu().numpy()


def outside_hull(region: np.ndarray, points: np.ndarray, transparent: np.ndarray, distance=None) -> dict:
    """Added points outside the visual hull (hull.lookup on the 128^3 carved hull, no margin), and how far outside:
    the quantiles of their voxels' distance to the hull's boundary (hull.surface_distance, in voxels; 0.5 is the
    first voxel out), for the transparent ones and for the rest. distance, if given, is surface_distance(region)."""
    out = ~hull.lookup(region, hull.GRID, points) if len(points) else np.zeros(0, bool)
    res = {"added_outside_hull": int(out.sum()), "transparent_outside_hull": int((out & transparent).sum())}
    if out.any():
        if distance is None:
            distance = hull.surface_distance(region, hull.GRID)
        n, e = hull.GRID, tetmesh.EXTENT
        idx = np.clip(np.floor((np.asarray(points)[out] + e) / (2 * e) * n).astype(np.int64), 0, n - 1)
        d = distance[(idx[:, 2] * n + idx[:, 1]) * n + idx[:, 0]]
        tr = np.asarray(transparent, bool)[out]
        for name, sel in (("transparent", tr), ("opaque", ~tr)):
            if sel.any():
                q = np.quantile(d[sel], [0.5, 0.9, 0.99])
                res[f"outside_voxels_{name}"] = {"p50": float(q[0]), "p90": float(q[1]), "p99": float(q[2])}
    return res


def premultiplied(scene_dir: Path, split: str, size: int):
    """The split's photos as premultiplied colour [N, size, size, 3] and alpha [N, size, size, 1], float32, box-averaged
    from the RGBA files as blender.composite_and_downsample averages them (not rounded): over a background b the
    photo is colour + b (1 - alpha), and over white it is blender's image before its rounding to 8 bits."""
    from PIL import Image
    _, frames = blender.read_frames(scene_dir, split)
    colours, alphas = [], []
    for frame in frames:
        with Image.open(Path(scene_dir) / (frame["file_path"].removeprefix("./") + ".png")) as im:
            x = np.asarray(im.convert("RGBA")).astype(np.float64) / 255.0
        h, w, _ = x.shape
        if h % size or w % size:
            raise ValueError(f"{w}x{h} is not a multiple of {size}")
        fy, fx = h // size, w // size
        pm = np.concatenate([x[..., :3] * x[..., 3:4], x[..., 3:4]], axis=2)
        pm = pm.reshape(size, fy, size, fx, 4).mean(axis=(1, 3))
        colours.append(pm[..., :3].astype(np.float32))
        alphas.append(pm[..., 3:].astype(np.float32))
    return np.stack(colours), np.stack(alphas)


def torch_log(x):
    import torch
    return torch.log(x.clamp_min(1e-30))


def finite_report(t) -> dict:
    """{"nonfinite": count, "size": n} of a tensor (or None)."""
    import torch
    if t is None:
        return None
    t = t.detach()
    return {"nonfinite": int((~torch.isfinite(t)).sum()), "size": int(t.numel())}


def dump_nonfinite(out: Path, fit: "Fit", it: int, view: int, cam: dict, background: float, img, loss,
                   kind: str) -> dict:
    """The state at the first non-finite loss or gradient (Book, 2026-11-21, after refine-jit-move2-r2-lego):
    OUT/nonfinite.npz with the positions, tets, params, their grads, the view, its jitter and background, and a
    report of which tensors are not finite, the planes (normals, offsets, heights) recomputed from the positions in
    float32 and in float64, sigma, the image and the loss; the mesh's smallest volumes and heights. Returned for
    fit.json; nonfinite_repro.py reproduces the render from the npz on the CPU in float64."""
    import torch
    import geomref
    pos = fit.motion.positions() if fit.moving() else np.asarray(fit.mesh.vertices)
    tets = np.asarray(fit.mesh.tets)
    arrays = {"vertices": pos, "tets": tets, "iteration": np.int64(it), "view": np.int64(view),
              "background": np.float64(background), "w2c": np.asarray(cam["w2c"]), "K": np.asarray(cam["K"]),
              "width": np.int64(cam["width"]), "height": np.int64(cam["height"])}
    if cam.get("jitter") is not None:
        arrays["jitter"] = torch.as_tensor(cam["jitter"]).cpu().numpy()
    if fit.moving():  # where the last swap (or re-mesh) left the vertices, and which vertex gradients are not finite
        arrays["anchor"] = fit.motion.anchor.detach().cpu().numpy()
        if fit.motion.verts.grad is not None:
            g = fit.motion.verts.grad.detach()
            arrays["vertex_grad_rows"] = torch.nonzero(~torch.isfinite(g).all(dim=1))[:, 0].cpu().numpy()
    report = {"kind": kind, "iteration": it, "view": view, "loss": finite_report(loss), "image": finite_report(img),
              "params": {}, "grads": {}}
    for k, v in fit.params.items():
        arrays[f"param_{k}"] = v.detach().cpu().numpy()
        report["params"][k] = finite_report(v)
        if v.grad is not None:
            arrays[f"grad_{k}"] = v.grad.detach().cpu().numpy()
            report["grads"][k] = finite_report(v.grad)
    if fit.moving() and fit.motion.verts.grad is not None:
        report["grads"]["vertices"] = finite_report(fit.motion.verts.grad)
    report["sigma"] = finite_report(fit.sigma())
    for dtype in (torch.float32, torch.float64):
        planes = geomref.planes(torch.as_tensor(pos, dtype=dtype), tets)
        report[f"planes_{str(dtype)[6:]}"] = {k: finite_report(planes[k]) for k in ("normals", "offsets", "heights")}
    vol = np.abs(tetmesh.signed_volumes(np.asarray(pos, np.float64), tets))
    hmin = refine.tet_heights(np.asarray(pos, np.float64), tets).min(axis=1)
    report["mesh"] = {"tets": int(len(tets)), "volume_min": float(vol.min()), "volume_median": float(np.median(vol)),
                      "height_min": float(hmin.min()), "height_median": float(np.median(hmin)),
                      "volume_under_1e-6_median": int((vol < 1e-6 * np.median(vol)).sum()),
                      "height_under_1e-3_median": int((hmin < 1e-3 * np.median(hmin)).sum())}
    np.savez(out / "nonfinite.npz", **arrays)
    (out / "nonfinite.json").write_text(json.dumps(report, indent=1))
    return report


def fit_out(log: dict) -> Path:
    return Path(log["out"])


def run(scene_dir: Path, out: Path, recipe: dict, device: str = "cuda", seconds: float | None = None,
        build_dir: Path | None = None, guard_mib: float | None = None, memory: ProcessMemory | None = None) -> dict:
    import torch
    t_start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    log = {"format": FORMAT, "recipe": recipe, "scene": scene_dir.name, "out": str(out), "stages": [],
           "remesh": [], "snapshots": [], "corner": None, "crosscheck": [], "complete": False}
    if recipe["renderer"] == "cuda":
        import trainer
        if build_dir is None:
            raise ValueError("the cuda renderer needs a build directory")
        built = Path(build_dir) / "build.json"
        log["build"] = json.loads(built.read_text()) if built.exists() else trainer.build(build_dir)
        trainer.load_extension(build_dir)
    write = lambda: (out / "fit.json").write_text(json.dumps(log, indent=1))  # noqa: E731
    train = blender.load_split(scene_dir, "train", recipe["size"])
    images = torch.as_tensor(train.images, device=device).float() / 255.0
    if recipe["background"] == "random":
        colour, alpha = premultiplied(scene_dir, "train", recipe["size"])
        colour, alpha = torch.as_tensor(colour, device=device), torch.as_tensor(alpha, device=device)
    t0 = time.perf_counter()
    region = hull.scene_hull(scene_dir)  # the visual hull: the object is inside it
    import placement as hqplacement  # hull.build, or its margin-weighted twin when placement has outer_voxels
    init = recipe["init"]
    if init is None:
        mesh = hqplacement.build(scene_dir, scene_dir.name, recipe["points"], recipe["placement"], region=region)
    else:
        mesh = tetmesh.load(Path(init["mesh"]))
    log["mesh_seconds"] = time.perf_counter() - t0
    fit = Fit(recipe, mesh, device)
    if init is not None and "model" in init:
        arrays, meta = tetloop.load_model(Path(init["model"]))
        if meta["mesh_sha256"] != mesh.meta["sha256"]:
            raise ValueError(f"{init['model']} was fitted on another mesh")
        fit.load(arrays)
        log["init"] = {"model": Path(init["model"]).name, "iterations": meta.get("iterations"),
                       "tets": int(len(mesh.tets))}
    elif init is not None:  # the mesh alone: the fit starts from init_density and grey on it
        log["init"] = {"mesh": Path(init["mesh"]).name, "model": None, "tets": int(len(mesh.tets))}
    if recipe["vertices"] is not None:
        import moving
        fit.motion = moving.Motion(fit, recipe["vertices"], recipe["iterations"], log)
    freeze_at = (recipe["iterations"] - recipe["vertices"]["freeze_last"]) if recipe["vertices"] else None
    check_cam = tetloop.camera(train, CHECK_VIEW)
    cuda = str(device).startswith("cuda")
    refines = set(refine_at(recipe))
    snapshots = set(recipe["snapshots"])
    gen = torch.Generator().manual_seed(recipe["seed"])
    # Their own streams, so that the view order is the same with them as without.
    jitter_gen = torch.Generator().manual_seed(recipe["seed"] + 1)
    background_gen = torch.Generator().manual_seed(recipe["seed"] + 2)
    held = set(recipe["holdout"])
    if any(v >= len(train.names) for v in held):
        raise ValueError(f"holdout names views past the split's {len(train.names)}")
    fitted = [v for v in range(len(train.names)) if v not in held]
    views = len(fitted)
    lam = recipe["ssim_lambda"]
    fit.per_tet["grad_acc"] = torch.zeros(len(mesh.tets), device=device)
    stage, stage_start, stage_t = 0, 0, time.perf_counter()
    hits = {"n": 0, "sum": 0, "max": 0}
    masked = {"steps": 0, "run": 0, "longest": 0, "loss": 0, "rows": {}, "first": None}
    profile = {"render": 0.0, "backward": 0.0, "adam": 0.0, "vertices": 0.0, "n": 0}

    def mark(on: bool) -> float:
        if on and cuda:
            torch.cuda.synchronize()
        return time.perf_counter() if on else 0.0
    if recipe["renderer"] != "tetref":
        import trainer
    loop_seconds, loss_value, order, truncated = 0.0, math.nan, None, False
    if memory is None and cuda and guard_mib is not None:
        memory = ProcessMemory.open()
    if cuda:
        fresh_stage_memory()
    if memory is not None:
        memory.sample()
    watch = PeakWatch(memory.used_mib).start() if memory is not None and memory.nvml is not None else None
    ratio = None  # the largest re-mesh peak reserved over its stage's (remesh_ratio)
    # Per-vertex colour: the barycentric rows vdensity.colour_weights guarded in the training renders' forwards (entry
    # and exit rows each; not the backward's recomputation), summed on the device and read at each stage's end.
    counting = fit.density_layout == "vertex" and fit.color == "vertex"
    guard_rows = torch.zeros((), dtype=torch.int64, device=device) if counting else None
    t_loop = time.perf_counter()
    paused = 0.0  # re-mesh and snapshot time, outside the loop's seconds

    def close_stage(it: int) -> float:
        nonlocal stage_t
        if cuda:
            torch.cuda.synchronize()
        now = time.perf_counter()
        entry = {"stage": stage, "from": stage_start, "to": it, "tets": int(len(fit.mesh.tets)),
                 "color": fit.color, "seconds": now - stage_t,
                 "seconds_per_iteration": (now - stage_t) / max(1, it - stage_start),
                 "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
                 "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20 if cuda else None}
        if watch is not None:  # the guard's view of this stage (PeakWatch), and what it says of the overhead
            entry["nvml_peak_mib"] = watch.take()
            memory.window(entry["nvml_peak_mib"], entry["torch_peak_reserved_mib"])
        if guard_rows is not None:
            entry["colour_rows_guarded"] = int(guard_rows)
            guard_rows.zero_()
        if hits["n"]:  # the trainer's hits a training render (trainer.STATS): mean, max, and the max's MiB kept
            entry.update(hits_mean=hits["sum"] / hits["n"], hits_max=hits["max"],
                         hits_max_mib=hits["max"] * trainer.HIT_BYTES / 2 ** 20)
        hits.update(n=0, sum=0, max=0)
        if profile["n"]:  # the synchronized steps' mean seconds a phase (PROFILE_EVERY)
            entry["profile"] = {k: profile[k] / profile["n"] for k in ("render", "backward", "adam", "vertices")}
            entry["profile"]["steps"] = profile["n"]
        profile.update(render=0.0, backward=0.0, adam=0.0, vertices=0.0, n=0)
        log["stages"].append(entry)
        return entry["torch_peak_reserved_mib"] or 0.0

    def snapshot(it: int, mark: str | None = None) -> None:
        if log["snapshots"] and log["snapshots"][-1]["iteration"] == it:
            log["snapshots"][-1]["truncated"] = mark == "truncated"
            write()
            return
        path = out / f"model-{it:06d}.npz"
        vdensity.save_model(path, fit.to_numpy(), {"recipe": recipe, "iterations": it, "mesh_sha256": fit.mesh.meta["sha256"],
                                                  "scene": scene_dir.name, "renderer": "tetref", "study": FORMAT})
        log["snapshots"].append({"iteration": it, "model": path.name, "mesh": mesh_file(out, fit.mesh).name,
                                 "tets": int(len(fit.mesh.tets)), "vertices": int(len(fit.mesh.vertices)),
                                 "color": fit.color, "loop_seconds": time.perf_counter() - t_loop - paused,
                                 "wall_seconds": time.perf_counter() - t_start, "last_loss": loss_value,
                                 "truncated": mark == "truncated"})
        write()

    write()
    it = 0
    for it in range(recipe["iterations"]):
        if it == recipe["stop_at"]:
            break
        if seconds is not None and time.perf_counter() - t_loop - paused > seconds:
            truncated = True
            break
        if it in refines or it == recipe["corner_at"]:
            peak = close_stage(it)
            t_pause = time.perf_counter()
            if it in refines:
                fit.sync()
                # The last step's gradients are spent (the next step sets them to None first): not held through the
                # re-mesh, whose own peaks are measured from here (ship r3 on the second GPU, 2026-11-26: NVML 8948 MiB
                # against a largest stage peak of 8274 reserved and 306 of overhead; no record covered the re-mesh).
                fit.optimizer.zero_grad(set_to_none=True)
                if cuda:
                    fresh_stage_memory()
                if watch is not None:
                    watch.take()  # the stage's pool, held until the release: the stage row has it
                if memory is not None:
                    memory.sample()
                over = memory.overhead_mib() if memory is not None else OVERHEAD_FALLBACK_MIB
                budget = guarded_budget(recipe["refine"]["budget_mib"], guard_mib, over)
                follows = any(x > it for x in refines)
                kept, added = remesh_stage(fit, train, images, recipe, len(log["remesh"]) + 1,
                                           fit.per_tet["grad_acc"], peak, check_cam, log, region, budget,
                                           None if guard_mib is None else {"guard_mib": guard_mib,
                                                                           "overhead_mib": over,
                                                                           "remesh_ratio": ratio,
                                                                           "remesh_follows": follows})
                if cuda:  # the re-mesh's own peaks, before the release below
                    row = log["remesh"][-1]
                    row.update(peak_reserved_mib=torch.cuda.max_memory_reserved() / 2 ** 20,
                               peak_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20)
                    ratio = remesh_ratio(ratio, row["peak_reserved_mib"], peak)
                    row["remesh_ratio_after"] = ratio
                    if memory is not None:
                        memory.sample()
                    if watch is not None:
                        row["nvml_peak_mib"] = watch.take()
                        memory.window(row["nvml_peak_mib"], row["peak_reserved_mib"])
                fit.per_tet["grad_acc"] = torch.zeros(len(fit.mesh.tets), device=device)
                if fit.moving():
                    fit.motion.after_remesh(kept, added, it)
            if it == recipe["corner_at"]:
                fit.color = "corner"
                fit.remap(None, expand_corners=True)
                log["corner"] = {"iteration": it, "tets": int(len(fit.mesh.tets))}
            write()
            if cuda:
                fresh_stage_memory()
            if watch is not None:
                watch.take()  # the re-mesh's pool, held until the release: its row has it
            if memory is not None:
                memory.sample()
                log["guard"] = dict(memory.record(), guard_mib=guard_mib)
            paused += time.perf_counter() - t_pause
            stage, stage_start, stage_t = stage + 1, it, time.perf_counter()
        if memory is not None and it % OVERHEAD_EVERY == 0:
            memory.sample()
        if it % views == 0:
            order = torch.randperm(views, generator=gen).tolist()
        i = fitted[order[it % views]]
        fit.set_lr(lr_scale(recipe, it))
        prof = it % PROFILE_EVERY == 0
        marks = [mark(prof)]
        cam = tetloop.camera(train, i)
        if recipe["jitter"]:
            cam["jitter"] = torch.rand((train.height, train.width, 2), generator=jitter_gen, dtype=torch.float64) - 0.5
        vdensity.GUARD_COUNT = guard_rows
        try:
            if recipe["background"] == "random":
                b = float(torch.rand((), generator=background_gen, dtype=torch.float64))
                img = fit.render(cam, background=b)
                gt = colour[i] + b * (1.0 - alpha[i])
            else:
                img = fit.render(cam)
                gt = images[i]
        finally:
            vdensity.GUARD_COUNT = None
        if recipe["renderer"] != "tetref":
            h = trainer.STATS["hits"]
            hits.update(n=hits["n"] + 1, sum=hits["sum"] + h, max=max(hits["max"], h))
        loss = (1.0 - lam) * (img - gt).abs().mean() + lam * (1.0 - tetloop.ssim_torch(img, gt))
        if recipe["tv"] is not None and fit.color == "tet":
            loss = loss + tv_penalty(fit.params, fit.pairs, recipe["tv"])
        marks.append(mark(prof))
        fit.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        marks.append(mark(prof))
        # A non-finite loss or param gradient: stop with the state dumped, or mask it (recipe "nonfinite").
        bad = not math.isfinite(loss.item()) or any(
            p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in fit.params.values())
        if bad and (recipe["nonfinite"] == "stop" or masked["run"] + 1 >= MASK_STOP):
            if "nonfinite" not in log:
                log["nonfinite"] = dump_nonfinite(out, fit, it, i, cam, b if recipe["background"] == "random" else
                                                  spec.BACKGROUND, img, loss, "loss or gradient")
            write()
            raise RuntimeError(f"a non-finite loss or gradient at iteration {it}"
                               + (f", {MASK_STOP} steps in a row" if recipe["nonfinite"] == "mask" else "")
                               + " (state in nonfinite.npz)")
        if bad:
            if "nonfinite" not in log:  # the first occurrence, dumped, and the fit goes on
                log["nonfinite"] = dump_nonfinite(out, fit, it, i, cam, b if recipe["background"] == "random" else
                                                  spec.BACKGROUND, img, loss, "loss or gradient (masked)")
            for k, p in fit.params.items():
                if p.grad is not None:
                    rows = ~torch.isfinite(p.grad.reshape(len(p.grad), -1)).all(dim=1)
                    if rows.any():
                        p.grad[rows] = 0
                        masked["rows"][k] = masked["rows"].get(k, 0) + int(rows.sum())
            masked.update(steps=masked["steps"] + 1, run=masked["run"] + 1,
                          longest=max(masked["longest"], masked["run"] + 1))
            masked["loss"] += 0 if math.isfinite(loss.item()) else 1
            log["nonfinite_masked"] = dict(masked, first=masked["first"] if masked["first"] is not None else it)
            masked["first"] = log["nonfinite_masked"]["first"]
        else:
            masked["run"] = 0
        # Density is per tet in every layout, so the demand accumulates whenever refinement is on (refine-vertex
        # included; the corner layout comes after the last re-mesh).
        if fit.params["density"].grad is not None and recipe["refine"] is not None:
            demand = density_demand(fit.params["density"].grad, recipe["refine"]["grad_sign"])
            if fit.density_layout == "vertex":  # each tet's demand: the mean of its corners'
                demand = demand[fit.prepared["tets"]].mean(1)
            fit.per_tet["grad_acc"] += demand
        fit.optimizer.step()
        marks.append(mark(prof))
        if fit.moving():  # the vertices' step (and any rebuild): training time, inside the loop's seconds
            rebuilds = len(log["vertices"]["rebuilds"])
            fit.motion.step(it)
            if it + 1 == freeze_at:
                fit.motion.freeze(it + 1)
            if len(log["vertices"]["rebuilds"]) != rebuilds:
                write()
        marks.append(mark(prof))
        if prof:
            for k, (a, z) in zip(("render", "backward", "adam", "vertices"), zip(marks, marks[1:])):
                profile[k] += z - a
            profile["n"] += 1
        loss_value = loss.item()
        if not math.isfinite(loss_value) and recipe["nonfinite"] == "stop":
            raise RuntimeError(f"loss is {loss_value} at iteration {it}")
        if recipe["renderer"] != "tetref" and (it + 1) % recipe["crosscheck_every"] == 0:
            t_pause = time.perf_counter()
            db = fit.crosscheck(check_cam)
            log["crosscheck"].append({"iteration": it + 1, "psnr": db, "tets": int(len(fit.mesh.tets)),
                                      "color": fit.color})
            if log.get("crosscheck_min") is None or db < log["crosscheck_min"]["psnr"]:
                log["crosscheck_min"] = {"iteration": it + 1, "psnr": db}
            if db < CROSSCHECK_WARN_DB and not log.get("crosscheck_warned"):
                log["crosscheck_warned"] = True
                log.setdefault("warnings", []).append(
                    f"cross-check {db:.1f} dB at iteration {it + 1}, under {CROSSCHECK_WARN_DB:.0f} (stops under "
                    f"{CROSSCHECK_DB:.0f})")
            write()
            paused += time.perf_counter() - t_pause
            if db < CROSSCHECK_DB:
                raise RuntimeError(f"the training renderer is {db:.1f} dB from tetref at iteration {it + 1}")
        if it + 1 in snapshots:
            t_pause = time.perf_counter()
            fit.sync()
            snapshot(it + 1)
            paused += time.perf_counter() - t_pause
    else:
        it = recipe["iterations"]
    close_stage(it)
    loop_seconds = time.perf_counter() - t_loop - paused
    if fit.motion is not None:
        if fit.moving():  # truncated before the freeze: end on a Delaunay mesh all the same
            fit.motion.freeze(it)
        fit.motion.close()
        v = log["vertices"]
        v["revert_share"] = v["swap_reverts"] / max(1, len(v["rebuilds"]))
    snapshot(it, "truncated" if truncated else None)
    if watch is not None:
        log["nvml_peak_after_mib"] = watch.take()  # the last snapshot's window
        watch.close()
    if memory is not None:
        memory.sample()
        log["guard"] = dict(memory.record(), guard_mib=guard_mib)
    log.update(complete=True, iterations_run=it, truncated=truncated, stopped_at=recipe["stop_at"],
               loop_seconds=loop_seconds,
               paused_seconds=paused, wall_seconds=time.perf_counter() - t_start)
    write()
    return {k: log[k] for k in ("iterations_run", "truncated", "loop_seconds", "paused_seconds", "wall_seconds")} | {
        "snapshots": [s["model"] for s in log["snapshots"]], "tets": int(len(fit.mesh.tets)),
        "crosscheck_min": log.get("crosscheck_min"), "warnings": log.get("warnings", [])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--build-dir", help="where the cuda renderer is built (recipe renderer cuda)")
    ap.add_argument("--guard-mib", type=float, help="the card-memory guard this fit runs under (study's limit): "
                                                    "re-meshes keep reserved + the measured overhead under it")
    args = ap.parse_args(argv)
    try:
        recipe = merged(json.loads(Path(args.recipe).read_text()))
    except (OSError, ValueError) as e:
        print(f"fit: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    if (out / "fit.json").exists():
        print(f"fit: {out} holds a fit", file=sys.stderr)
        return 2
    try:
        summary = run(Path(args.scene_dir), out, recipe, args.device, args.seconds,
                      Path(args.build_dir) if args.build_dir else None, args.guard_mib)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"fit: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
