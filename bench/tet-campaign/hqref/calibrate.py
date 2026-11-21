"""The CUDA training renderer's calibration on the card (MOVING.md, stage 1): its image against tetref's, its
gradients against tetref's float64 autograd, and a training step's time against tetref's, on hull meshes.

    <tet env>/bin/python -I calibrate.py --scene-dir DIR --out OUT.json --build-dir DIR
        [--points 200000,300000] [--views 8] [--grad-size 200] [--grad-views 2] [--iterations 60]
        [--fitted MESH.npz:MODEL.npz] [--device cuda]

Run by hand on the node, one card, nothing else on it, after sync.sh; CUDA_VISIBLE_DEVICES is read, never set. The
module is built first into --build-dir (trainer.build: the env's nvcc, every cache under --build-dir; the
environment and toolchain go in OUT's "build"). For
each point count, the scene's hull mesh (hull.build, the reference's placement) and, with --fitted, also that
fitted model on its own mesh; on each, in the tet layout and the corner layout (each tet's SH copied to its
corners, plus noise, so the corners differ):
1. forward: the first --views test cameras at 400 x 400, trainer (cuda) against tetref (float32), both clamped as
   scoring clamps them: PSNR, max_abs, and the share of channels off by more than BAD_LEVEL (2/255);
   it passes at PSNR >= FORWARD_DB and that share <= BAD_SHARE (renderdiff's measures; tetref's own float32
   face-plane ties reach 0.01 on single pixels, so max_abs is reported, not judged);
2. gradients: --grad-views test cameras at --grad-size pixels (K scaled), loss sum(image * w) with fixed random w.
   The truth is geomref's autograd in float64 (tetref's image, with vertex gradients). Against it, on the same
   parameters: tetref's own autograd in float32 (the control: what the arms train with), and trainer.render_geom in
   float32 in each of trainer.PREFIX_MODES (how the backward forms C - prefix: float, Kahan, double). For the
   densities, the colours and the vertices, the relative L2 error and gradcheck's bad_fraction (|a - b| > RTOL |b|
   + ATOL rms(b)); per mode, where the bad elements sit (where_bad: histograms of log10 |g64| and of the tet's
   largest entry transmittance, bad against all); and, reported, the vertex gradient again with w on the pixels
   whose ray grazes an edge alone (a hit under GRAZING of its tet's smallest height). A mode passes strictly at
   rel_l2 <= GRAD_REL_L2 and bad_fraction <= GRAD_BAD, or against the controls: the densities and colours at
   rel_l2 <= GRAD_REL_L2 and bad_fraction <= tetref32's (Book's rule on calib-2, "params_passed_control"), and the
   vertices no worse than geomref32's, geomref's autograd in float32 (calib-3, Book 2026-11-20: the vertex
   gradients' float32 control): rel_l2 and bad_fraction each at most VERTEX_MARGIN times geomref32's, or under the
   strict bar. For the vertices also where_bad per vertex (its star's largest visibility, its star's mean edge
   against the mesh's median) and the share of the squared error in the ten worst vertices (outliers or broad);
   prefix_decision() applies Book's rule over all cases (calibrate.json "prefix");
3. speed: --iterations training steps (tetloop's loss on the train views in order, Adam), after WARMUP, with tetref,
   and with the trainer without and with vertex gradients (cuda, cuda-geom; the vertices are not stepped), each in
   every prefix mode, in the tet layout: seconds per step, the speedup over tetref and PyTorch's peaks.
Random parameters are drawn for the hull meshes: raw densities N(-1, 2.5) (about a third of the tets past
opacity 0.5), SH N(0, 0.3). --grad-only skips 1 and 3 (calib-3: the gradients alone), --prefix-modes checks only
the modes named. OUT.json is written after each step. Exit status: 0 every check passed, 1 a check
failed or a step erred (OUT says which), 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import blender  # noqa: E402
import hull  # noqa: E402
import quality  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORWARD_DB = 60.0
BAD_LEVEL = 2.0 / 255.0
BAD_SHARE = 1e-4
GRAD_REL_L2 = 1e-3
GRAD_BAD = 1e-3
RTOL, ATOL = 1e-3, 1e-4  # gradcheck's
GRAZING = 0.01  # a hit shorter than this of its tet's smallest height grazes an edge (reported, not judged)
WARMUP = 5
# The vertex gradients against geomref32 (calib-3): CUDA and geomref sum in different orders, and the vertex error is
# dominated by a few vertices (the CPU repro, MOVING.md), so "no worse" allows this factor. Book sets it.
VERTEX_MARGIN = 1.5
SIZE_BINS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf]  # a vertex's star mean edge over the mesh's median
FORMAT = "aos-ch13-hqref-calibrate-3"


def random_params(T: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {"density": rng.normal(-1.0, 2.5, T).astype(np.float32), "sh": rng.normal(0, 0.3, (T, 4, 3)).astype(np.float32)}


def to_corner(params: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    sh = np.asarray(params["sh"], np.float32)
    corner = np.repeat(sh[:, None], 4, axis=1) + rng.normal(0, 0.1, (len(sh), 4, 4, 3)).astype(np.float32)
    return {"density": params["density"], "corner_sh": corner}


def image_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.clip(a, 0, 1), np.clip(b, 0, 1)
    d = np.abs(a - b)
    return {"psnr": quality.psnr(a, b), "max_abs": float(d.max()), "bad_share": float((d > BAD_LEVEL).mean())}


def grad_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    rms = float(np.sqrt(np.mean(b * b))) if len(b) else 0.0
    norm = float(np.linalg.norm(b))
    return {"rel_l2": float(np.linalg.norm(a - b) / norm) if norm > 0 else float(np.linalg.norm(a)),
            "bad_fraction": float((np.abs(a - b) > RTOL * np.abs(b) + ATOL * rms).mean()), "rms": rms}


def scaled(camera: dict, size: int) -> dict:
    s = size / camera["width"]
    K = np.array(camera["K"], np.float64)
    K[:2] *= s
    return dict(camera, K=K, width=size, height=int(round(camera["height"] * s)))


def grazing_pixels(mesh: tetmesh.TetMesh, camera: dict, device: str):
    """[H, W] bool: pixels whose ray has an edge-grazing hit, one whose segment is shorter than GRAZING of its tet's
    smallest height (tetref's plane test in float64): MOVING.md's named risk for the vertex gradient."""
    import torch
    from tetref import vectorized as tv
    import refine
    m = tv.prepare(mesh.vertices, mesh.tets, dtype=torch.float64, device=device)
    hmin = torch.as_tensor(refine.tet_heights(mesh.vertices, mesh.tets).min(axis=1), device=device)
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, torch.float64, device)
    c0, c1, r0, r1 = tv.screen_boxes(m, w2c, K, W, H)
    mask = torch.zeros(H * W, dtype=torch.bool, device=device)
    with torch.no_grad():
        for row0 in range(0, H, tv.CHUNK_ROWS):
            pix, tet = tv.band_pairs(c0, c1, r0, r1, row0, min(row0 + tv.CHUNK_ROWS, H), W)
            _, length, hit = tv.segments(m, origin, dirs, pix, tet)
            mask[pix[hit & (length < GRAZING * hmin[tet])]] = True
    return mask.reshape(H, W)


def check_model(mesh: tetmesh.TetMesh, params: dict, test, args, device: str) -> dict:
    import torch
    import geomref
    import tetref
    import trainer
    out = {"tets": int(len(mesh.tets))}
    modes = getattr(args, "prefix_modes", None) or list(trainer.PREFIX_MODES)
    m32 = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                         torch.as_tensor(mesh.tets, dtype=torch.long, device=device), device=device)
    p32 = {k: torch.as_tensor(v, device=device) for k, v in params.items()}
    rows = []
    with torch.no_grad():
        for i in range(0 if getattr(args, "grad_only", False) else min(args.views, len(test.names))):
            cam = tetloop.camera(test, i)
            a = trainer.render(m32, p32, cam, backend="cuda").double().cpu().numpy()
            b = tetref.render(m32, p32, cam).double().cpu().numpy()
            rows.append(image_metrics(a, b))
    if rows:
        out["forward"] = {"views": rows, "psnr_min": min(r["psnr"] for r in rows),
                          "bad_share_max": max(r["bad_share"] for r in rows), "max_abs": max(r["max_abs"] for r in rows)}
        out["forward"]["passed"] = (out["forward"]["psnr_min"] >= FORWARD_DB
                                    and out["forward"]["bad_share_max"] <= BAD_SHARE)
    key = [k for k in params if k != "density"][0]
    rng = np.random.default_rng(1)
    grows = []
    for i in range(min(args.grad_views, len(test.names))):
        cam = scaled(tetloop.camera(test, i), args.grad_size)
        w = rng.normal(size=(cam["height"], cam["width"], 3))
        graze = grazing_pixels(mesh, cam, device).cpu().numpy()
        row = {"grazing_pixels": int(graze.sum()), "modes": {}}
        weights = {"all": w, "grazing": w * graze[..., None] if graze.any() else None}
        # The truth: geomref's autograd in float64 (tetref's image, with vertex gradients).
        ref = {part: gradients("geomref64", mesh, params, cam, wt, device) for part, wt in weights.items()
               if wt is not None}
        # The control: tetref itself in float32 (what the arms train with today) on the same model and view.
        control = gradients("tetref32", mesh, params, cam, w, device)
        row["tetref32"] = {k: grad_metrics(control[k], ref["all"][k]) for k in ("density", key)}
        vis = tet_visibility(mesh, params, cam, device)
        # The vertices' control: geomref itself in float32 (calib-3).
        vcontrol = gradients("geomref32", mesh, params, cam, w, device)["vertices"]
        row["geomref32"] = {"vertices": grad_metrics(vcontrol, ref["all"]["vertices"]),
                            "where_bad": vertex_where_bad(mesh, vcontrol, ref["all"]["vertices"], vis)}
        for mode in modes:
            trainer.PREFIX = mode
            got = {part: gradients("trainer", mesh, params, cam, wt, device) for part, wt in weights.items()
                   if wt is not None}
            m = {k: grad_metrics(got["all"][k], ref["all"][k]) for k in ("density", key, "vertices")}
            if "grazing" in got:
                m["grazing"] = grad_metrics(got["grazing"]["vertices"], ref["grazing"]["vertices"])
            m["where_bad"] = {k: where_bad(got["all"][k], ref["all"][k], vis) for k in ("density", key)}
            m["where_bad"]["vertices"] = vertex_where_bad(mesh, got["all"]["vertices"], ref["all"]["vertices"], vis)
            row["modes"][mode] = m
        trainer.PREFIX = "float"
        grows.append(row)
    out["grad"] = {"views": grows, "size": args.grad_size,
                   "tetref32_bad_fraction_max": max(g["tetref32"][k]["bad_fraction"] for g in grows
                                                    for k in ("density", key)),
                   "tetref32_rel_l2_max": max(g["tetref32"][k]["rel_l2"] for g in grows for k in ("density", key)),
                   "geomref32_rel_l2_max": max(g["geomref32"]["vertices"]["rel_l2"] for g in grows),
                   "geomref32_bad_fraction_max": max(g["geomref32"]["vertices"]["bad_fraction"] for g in grows),
                   "vertex_margin": VERTEX_MARGIN, "modes": {}}
    out["grad"]["modes"] = {mode: judge([g["modes"][mode] for g in grows], key, out["grad"]) for mode in modes}
    out["grad"]["passed"] = any(r["passed_strict"] or r["passed_control"] for r in out["grad"]["modes"].values())
    return out


def judge(mm: list, key: str, grad: dict) -> dict:
    """One prefix mode's verdict over its views: strict (every gradient under GRAD_REL_L2 and GRAD_BAD), and
    against the controls (the params: rel_l2 under GRAD_REL_L2, bad_fraction at most tetref32's; the vertices:
    rel_l2 and bad_fraction each under the strict bar or at most VERTEX_MARGIN times geomref32's)."""
    params, judged = ("density", key), ("density", key, "vertices")
    r = {"rel_l2_max": max(m[k]["rel_l2"] for m in mm for k in judged),
         "bad_fraction_max": max(m[k]["bad_fraction"] for m in mm for k in judged),
         "params_rel_l2_max": max(m[k]["rel_l2"] for m in mm for k in params),
         "params_bad_fraction_max": max(m[k]["bad_fraction"] for m in mm for k in params),
         "vertices_rel_l2_max": max(m["vertices"]["rel_l2"] for m in mm),
         "vertices_bad_fraction_max": max(m["vertices"]["bad_fraction"] for m in mm),
         "grazing_vertices_rel_l2_max": max((m["grazing"]["rel_l2"] for m in mm if "grazing" in m), default=None)}
    r["passed_strict"] = r["rel_l2_max"] <= GRAD_REL_L2 and r["bad_fraction_max"] <= GRAD_BAD
    r["params_passed_control"] = (r["params_rel_l2_max"] <= GRAD_REL_L2
                                  and r["params_bad_fraction_max"] <= grad["tetref32_bad_fraction_max"])
    r["vertices_passed_control"] = (
        r["vertices_rel_l2_max"] <= max(GRAD_REL_L2, VERTEX_MARGIN * grad["geomref32_rel_l2_max"])
        and r["vertices_bad_fraction_max"] <= max(GRAD_BAD, VERTEX_MARGIN * grad["geomref32_bad_fraction_max"]))
    r["passed_control"] = r["params_passed_control"] and r["vertices_passed_control"]
    return r


def gradients(which: str, mesh: tetmesh.TetMesh, params: dict, cam: dict, weight, device: str) -> dict:
    """{param: gradient (float64 numpy)} of sum(image * weight): "trainer" (render_geom, CUDA, float32, with the
    vertices), "geomref64" (float64 autograd, with the vertices), "geomref32" (the same in float32: the vertex
    gradients' control) or "tetref32" (tetref's autograd, float32, on the prepared mesh: the params only)."""
    import torch
    import geomref
    import tetref
    import trainer
    dtype = torch.float64 if which == "geomref64" else torch.float32
    p = {k: torch.tensor(np.asarray(x), dtype=dtype, device=device, requires_grad=True) for k, x in params.items()}
    v = None
    if which not in ("trainer", "geomref64", "geomref32", "tetref32"):
        raise ValueError(f"unknown gradient source {which!r}")
    if which == "tetref32":
        m = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                           torch.as_tensor(mesh.tets, dtype=torch.long, device=device), device=device)
        img = tetref.render(m, p, cam)
    else:
        v = torch.tensor(mesh.vertices, dtype=dtype, device=device, requires_grad=True)
        img = (trainer.render_geom(v, mesh.tets, p, cam, backend="cuda") if which == "trainer"
               else geomref.render(v, mesh.tets, p, cam))
    (img * torch.as_tensor(weight, dtype=dtype, device=device)).sum().backward()
    out = {k: x.grad.double().cpu().numpy() for k, x in p.items()}
    if v is not None:
        out["vertices"] = v.grad.double().cpu().numpy()
    return out


def tet_visibility(mesh: tetmesh.TetMesh, params: dict, cam: dict, device: str) -> np.ndarray:
    """[T]: each tet's largest entry transmittance over its hits in the view (float64, tetref's order and scan); 0
    for a tet no ray meets."""
    import torch
    from tetref import vectorized as tv
    m = tv.prepare(mesh.vertices, mesh.tets, dtype=torch.float64, device=device)
    sigma = torch.nn.functional.softplus(torch.as_tensor(np.asarray(params["density"]), dtype=torch.float64,
                                                         device=device))
    W, H = int(cam["width"]), int(cam["height"])
    origin, dirs, w2c, K = tv.camera_rays(cam, torch.float64, device)
    c0, c1, r0, r1 = tv.screen_boxes(m, w2c, K, W, H)
    vis = torch.zeros(len(mesh.tets), dtype=torch.float64, device=device)
    with torch.no_grad():
        for row0 in range(0, H, tv.CHUNK_ROWS):
            pix, tet = tv.band_pairs(c0, c1, r0, r1, row0, min(row0 + tv.CHUNK_ROWS, H), W)
            t_in, length, hit = tv.segments(m, origin, dirs, pix, tet)
            pix, tet, t_in, length = pix[hit], tet[hit], t_in[hit], length[hit]
            if not len(pix):
                continue
            o = tv.order(pix, t_in, "key")
            pix, tet, length = pix[o], tet[o], length[o]
            first, run = tv.runs(pix)
            log_t, _ = tv.log_transmittance_float64(sigma[tet] * length, first, run)
            vis.scatter_reduce_(0, tet, torch.exp(log_t), reduce="amax")
    return vis.cpu().numpy()


G_BINS = [-np.inf, -12, -10, -8, -6, -4, -2, np.inf]  # log10 |g64|
# The tet's largest entry transmittance; the first bin is exactly 0 (a tet no ray meets in the view).
T_BINS = [-0.5, 1e-300, 1e-6, 1e-4, 1e-2, 0.1, 0.5, 1.0 + 1e-9]


def where_bad(a: np.ndarray, b: np.ndarray, vis: np.ndarray) -> dict:
    """Histograms, bad elements against all, of log10 |b| (the float64 gradient) and of the element's tet's
    visibility: where gradcheck's bad elements sit."""
    a2, b2 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    per_tet = b2.size // len(vis)
    a1, b1 = a2.reshape(len(vis), per_tet), b2.reshape(len(vis), per_tet)
    rms = float(np.sqrt(np.mean(b1 * b1))) if b1.size else 0.0
    bad = np.abs(a1 - b1) > RTOL * np.abs(b1) + ATOL * rms
    lg = np.log10(np.maximum(np.abs(b1), 1e-300))
    tv_ = np.repeat(vis[:, None], per_tet, axis=1)
    return {"bad": int(bad.sum()), "elements": int(bad.size), "atol": ATOL * rms,
            "log10_g_bins": G_BINS[1:-1], "log10_g_bad": np.histogram(lg[bad], G_BINS)[0].tolist(),
            "log10_g_all": np.histogram(lg, G_BINS)[0].tolist(),
            "visibility_bins": ["0", "<1e-6", "<1e-4", "<1e-2", "<0.1", "<0.5", "<=1"], "visibility_bad": np.histogram(tv_[bad], T_BINS)[0].tolist(),
            "visibility_all": np.histogram(tv_, T_BINS)[0].tolist()}


def vertex_where_bad(mesh: tetmesh.TetMesh, a: np.ndarray, b: np.ndarray, vis: np.ndarray) -> dict:
    """where_bad for the vertex gradients [V, 3], each vertex placed by its star's largest tet visibility; plus,
    bad against all, by its star's mean edge length over the mesh's median (SIZE_BINS), and the share of the
    squared error in the TOP worst vertices."""
    V = len(mesh.vertices)
    vvis = np.zeros(V)
    for k in range(4):
        np.maximum.at(vvis, mesh.tets[:, k], vis)
    P = mesh.vertices[mesh.tets]
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    total, count = np.zeros(V), np.zeros(V)
    for i, j in edges:
        length = np.linalg.norm(P[:, i] - P[:, j], axis=1)
        for v in (i, j):
            np.add.at(total, mesh.tets[:, v], length)
            np.add.at(count, mesh.tets[:, v], 1)
    size = total / np.maximum(count, 1)
    rel = size / np.median(size[count > 0])
    out = where_bad(a, b, vvis)
    a2, b2 = np.asarray(a, np.float64).reshape(V, -1), np.asarray(b, np.float64).reshape(V, -1)
    rms = float(np.sqrt(np.mean(b2 * b2))) if b2.size else 0.0
    bad = (np.abs(a2 - b2) > RTOL * np.abs(b2) + ATOL * rms).any(axis=1)
    err2 = ((a2 - b2) ** 2).sum(axis=1)
    out.update(size_bins=SIZE_BINS[1:-1], size_bad=np.histogram(rel[bad], SIZE_BINS)[0].tolist(),
               size_all=np.histogram(rel, SIZE_BINS)[0].tolist(),
               top_share=float(np.sort(err2)[-TOP:].sum() / err2.sum()) if err2.sum() > 0 else 0.0)
    return out


TOP = 10


def speed(mesh: tetmesh.TetMesh, train, args, device: str) -> dict:
    import torch
    import fit
    images = torch.as_tensor(train.images, device=device).float() / 255.0
    out = {}
    import trainer
    runs = [("tetref", "float")] + [(r, m) for r in ("cuda", "cuda-geom") for m in trainer.PREFIX_MODES]
    for renderer, mode in runs:
        trainer.PREFIX = mode
        name = renderer if renderer == "tetref" else f"{renderer}-{mode}"
        recipe = fit.merged({"renderer": renderer.split("-")[0]})
        f = fit.Fit(recipe, mesh, device)
        verts = None
        if renderer == "cuda-geom":  # the step with vertex gradients (stage 2), the vertices left in place
            verts = torch.tensor(mesh.vertices, device=device, requires_grad=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = None
        for it in range(WARMUP + args.iterations):
            if it == WARMUP:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            i = it % len(train.names)
            cam = tetloop.camera(train, i)
            if verts is None:
                img = f.render(cam)
            else:
                img = trainer.render_geom(verts, mesh.tets, tetloop.render_params(f.params, f.color), cam)
            gt = images[i]
            loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1.0 - tetloop.ssim_torch(img, gt))
            f.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            f.optimizer.step()
        torch.cuda.synchronize()
        out[name] = {"seconds_per_iteration": (time.perf_counter() - t0) / args.iterations,
                         "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                         "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20,
                         "last_loss": float(loss.item())}
        del f, img, loss
        torch.cuda.empty_cache()
    trainer.PREFIX = "float"
    for name in list(out):
        if name != "tetref":
            out[name]["speedup"] = out["tetref"]["seconds_per_iteration"] / out[name]["seconds_per_iteration"]
    return out


def prefix_decision(report: dict) -> dict:
    """Book's rule (2026-11-20) on calib-2: a prefix mode may train arms if, on every checked case, its gradients'
    rel L2 is at most GRAD_REL_L2 and its bad_fraction at most tetref's own float32 bad_fraction; a mode that also
    passes the strict bar (bad_fraction at most GRAD_BAD) for under 10% more seconds a step than "float" is kept
    regardless. The choice: the strict mode if one qualifies, else the cheapest mode that passes the control."""
    cases = [c for c in report["cases"] if "grad" in c]
    speeds = [c["speed"] for c in report["cases"] if c.get("speed")]
    out = {}
    for mode in [m for m in ("float", "kahan", "double") if cases and all(m in c["grad"]["modes"] for c in cases)]:
        ok_control = bool(cases) and all(c["grad"]["modes"][mode]["passed_control"] for c in cases)
        ok_strict = bool(cases) and all(c["grad"]["modes"][mode]["passed_strict"] for c in cases)
        cost = max((sp[f"cuda-{mode}"]["seconds_per_iteration"] / sp["cuda-float"]["seconds_per_iteration"]
                    for sp in speeds if f"cuda-{mode}" in sp), default=None)
        out[mode] = {"passes_control": ok_control, "passes_strict": ok_strict, "cost_vs_float": cost}
    strict = [m for m, r in out.items() if r["passes_strict"] and (r["cost_vs_float"] or 1.0) < 1.10]
    control = [m for m, r in out.items() if r["passes_control"]]
    pick = strict[0] if strict else (min(control, key=lambda m: out[m]["cost_vs_float"] or 1.0) if control else None)
    return {"modes": out, "choice": pick}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--points", default="200000,300000")
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--grad-size", type=int, default=200)
    ap.add_argument("--grad-views", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--fitted")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--grad-only", action="store_true", help="the gradients alone: no forward, no speed (calib-3)")
    ap.add_argument("--prefix-modes", default="", help="comma list of trainer.PREFIX_MODES to check (default all)")
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists():
        print(f"calibrate: {out_path} exists", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import torch
    import trainer
    args.prefix_modes = [m for m in args.prefix_modes.split(",") if m] or list(trainer.PREFIX_MODES)
    if set(args.prefix_modes) - set(trainer.PREFIX_MODES):
        print(f"calibrate: prefix modes are {trainer.PREFIX_MODES}", file=sys.stderr)
        return 2
    report = {"format": FORMAT, "scene": Path(args.scene_dir).name, "args": vars(args), "cases": [],
              "thresholds": {"forward_db": FORWARD_DB, "bad_level": BAD_LEVEL, "bad_share": BAD_SHARE,
                             "grad_rel_l2": GRAD_REL_L2, "grad_bad": GRAD_BAD, "rtol": RTOL, "atol": ATOL,
                             "vertex_margin": VERTEX_MARGIN},
              "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "torch": torch.__version__}
    save = lambda: out_path.write_text(json.dumps(report, indent=1))  # noqa: E731
    failed = False
    try:
        report["build"] = trainer.build(args.build_dir)
        trainer.load_extension(args.build_dir)
        scene_dir = Path(args.scene_dir)
        test = blender.load_split(scene_dir, "test", blender.SIZE)
        train = blender.load_split(scene_dir, "train", blender.SIZE)
        region = hull.scene_hull(scene_dir)
        models = []
        for points in [int(p) for p in args.points.split(",") if p]:
            mesh = hull.build(scene_dir, scene_dir.name, points, hull=region)
            models.append((f"hull-{points}", mesh, random_params(len(mesh.tets), points)))
        if args.fitted:
            mesh_path, model_path = args.fitted.split(":")
            arrays, _ = tetloop.load_model(Path(model_path))
            models.append(("fitted", tetmesh.load(Path(mesh_path)), arrays))
    except Exception as e:  # noqa: BLE001 - reported
        report["error"] = f"{type(e).__name__}: {e}"
        save()
        print(f"calibrate: {report['error']}", file=sys.stderr)
        return 1
    save()
    for name, mesh, params in models:
        for layout, p in (("tet", params), ("corner", to_corner(params, 7))):
            case = {"model": name, "layout": layout}
            report["cases"].append(case)
            try:
                case.update(check_model(mesh, p, test, args, args.device))
                failed |= not (case.get("forward", {"passed": True})["passed"] and case["grad"]["passed"])
            except Exception as e:  # noqa: BLE001 - reported, then the rest goes on
                case["error"] = f"{type(e).__name__}: {e}"
                failed = True
            torch.cuda.empty_cache()
            save()
        if name.startswith("hull-") and not args.grad_only:
            case = {"model": name, "speed": None}
            report["cases"].append(case)
            try:
                case["speed"] = speed(mesh, train, args, args.device)
                case["tets"] = int(len(mesh.tets))
            except Exception as e:  # noqa: BLE001
                case["error"] = f"{type(e).__name__}: {e}"
                failed = True
            torch.cuda.empty_cache()
            save()
    report["prefix"] = prefix_decision(report)
    report["passed"] = not failed
    save()
    print(json.dumps({"passed": not failed, "out": str(out_path)}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
