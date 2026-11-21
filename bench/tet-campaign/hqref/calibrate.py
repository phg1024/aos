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
2. gradients: --grad-views test cameras at --grad-size pixels (K scaled), loss sum(image * w) with fixed random w,
   trainer.render_geom (float32) against geomref's autograd in float64 on the same parameters (geomref is tetref's
   image, with vertex gradients): for the densities, the colours and the vertices, the relative L2 error and
   gradcheck's bad_fraction (|a - b| > RTOL |b| + ATOL rms(b)); it passes at rel_l2 <= GRAD_REL_L2 and
   bad_fraction <= GRAD_BAD. Beside it, reported and not judged, the vertex gradient again with w on the pixels
   whose ray grazes an edge alone (a hit shorter than GRAZING of its tet's smallest height): MOVING.md's risk;
3. speed: --iterations training steps (tetloop's loss on the train views in order, Adam), after WARMUP, with tetref,
   with the trainer, and with the trainer and vertex gradients (cuda-geom; the vertices are not stepped), in the
   tet layout: seconds per step and PyTorch's peaks.
Random parameters are drawn for the hull meshes: raw densities N(-1, 2.5) (about a third of the tets past
opacity 0.5), SH N(0, 0.3). OUT.json is written after each step. Exit status: 0 every check passed, 1 a check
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
FORMAT = "aos-ch13-hqref-calibrate-1"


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
    m32 = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                         torch.as_tensor(mesh.tets, dtype=torch.long, device=device), device=device)
    p32 = {k: torch.as_tensor(v, device=device) for k, v in params.items()}
    rows = []
    with torch.no_grad():
        for i in range(min(args.views, len(test.names))):
            cam = tetloop.camera(test, i)
            a = trainer.render(m32, p32, cam, backend="cuda").double().cpu().numpy()
            b = tetref.render(m32, p32, cam).double().cpu().numpy()
            rows.append(image_metrics(a, b))
    out["forward"] = {"views": rows, "psnr_min": min(r["psnr"] for r in rows),
                      "bad_share_max": max(r["bad_share"] for r in rows), "max_abs": max(r["max_abs"] for r in rows)}
    out["forward"]["passed"] = out["forward"]["psnr_min"] >= FORWARD_DB and out["forward"]["bad_share_max"] <= BAD_SHARE
    key = [k for k in params if k != "density"][0]
    rng = np.random.default_rng(1)
    grows = []
    for i in range(min(args.grad_views, len(test.names))):
        cam = scaled(tetloop.camera(test, i), args.grad_size)
        w = rng.normal(size=(cam["height"], cam["width"], 3))
        graze = grazing_pixels(mesh, cam, device).cpu().numpy()
        row = {"grazing_pixels": int(graze.sum())}
        # Stage 2: the vertices too, trainer.render_geom (float32) against geomref (float64 autograd); once with w
        # over the whole image (judged) and once with w on the grazing pixels alone (reported).
        for part, weight in (("all", w), ("grazing", w * graze[..., None])):
            if part == "grazing" and not graze.any():
                row["grazing"] = None
                continue
            grads = {}
            for name, dtype in (("trainer", torch.float32), ("geomref64", torch.float64)):
                v = torch.tensor(mesh.vertices, dtype=dtype, device=device, requires_grad=True)
                p = {k: torch.tensor(np.asarray(x), dtype=dtype, device=device, requires_grad=True)
                     for k, x in params.items()}
                img = (trainer.render_geom(v, mesh.tets, p, cam, backend="cuda") if name == "trainer"
                       else geomref.render(v, mesh.tets, p, cam))
                (img * torch.as_tensor(weight, dtype=dtype, device=device)).sum().backward()
                grads[name] = {k: x.grad.double().cpu().numpy() for k, x in p.items()}
                grads[name]["vertices"] = v.grad.double().cpu().numpy()
                del p, img, v
            metrics = {k: grad_metrics(grads["trainer"][k], grads["geomref64"][k]) for k in ("density", key, "vertices")}
            if part == "all":
                row.update(metrics)
            else:
                row["grazing"] = metrics["vertices"]
        grows.append(row)
    judged = ("density", key, "vertices")
    out["grad"] = {"views": grows, "size": args.grad_size,
                   "rel_l2_max": max(g[k]["rel_l2"] for g in grows for k in judged),
                   "bad_fraction_max": max(g[k]["bad_fraction"] for g in grows for k in judged),
                   "grazing_vertices_rel_l2_max": max((g["grazing"]["rel_l2"] for g in grows if g.get("grazing")),
                                                      default=None)}
    out["grad"]["passed"] = out["grad"]["rel_l2_max"] <= GRAD_REL_L2 and out["grad"]["bad_fraction_max"] <= GRAD_BAD
    return out


def speed(mesh: tetmesh.TetMesh, train, args, device: str) -> dict:
    import torch
    import fit
    images = torch.as_tensor(train.images, device=device).float() / 255.0
    out = {}
    for renderer in ("tetref", "cuda", "cuda-geom"):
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
                import trainer
                img = trainer.render_geom(verts, mesh.tets, tetloop.render_params(f.params, f.color), cam)
            gt = images[i]
            loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1.0 - tetloop.ssim_torch(img, gt))
            f.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            f.optimizer.step()
        torch.cuda.synchronize()
        out[renderer] = {"seconds_per_iteration": (time.perf_counter() - t0) / args.iterations,
                         "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
                         "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20,
                         "last_loss": float(loss.item())}
        del f, img, loss
        torch.cuda.empty_cache()
    out["speedup"] = out["tetref"]["seconds_per_iteration"] / out["cuda"]["seconds_per_iteration"]
    out["speedup_geom"] = out["tetref"]["seconds_per_iteration"] / out["cuda-geom"]["seconds_per_iteration"]
    return out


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
    args = ap.parse_args(argv)
    out_path = Path(args.out)
    if out_path.exists():
        print(f"calibrate: {out_path} exists", file=sys.stderr)
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import torch
    import trainer
    report = {"format": FORMAT, "scene": Path(args.scene_dir).name, "args": vars(args), "cases": [],
              "thresholds": {"forward_db": FORWARD_DB, "bad_level": BAD_LEVEL, "bad_share": BAD_SHARE,
                             "grad_rel_l2": GRAD_REL_L2, "grad_bad": GRAD_BAD, "rtol": RTOL, "atol": ATOL},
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
                failed |= not (case["forward"]["passed"] and case["grad"]["passed"])
            except Exception as e:  # noqa: BLE001 - reported, then the rest goes on
                case["error"] = f"{type(e).__name__}: {e}"
                failed = True
            torch.cuda.empty_cache()
            save()
        if name.startswith("hull-"):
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
    report["passed"] = not failed
    save()
    print(json.dumps({"passed": not failed, "out": str(out_path)}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
