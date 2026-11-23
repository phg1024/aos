"""Saturated tets in a fitted model (Book, 2026-11-22): refine-js-logd-lego's densities reach exp(30), sigma()'s clamp
in log density. A clamped tet has no gradient, and a saturated one (optical thickness sigma s well over 10) almost
none: an opaque tet in the wrong place cannot be faded out. How many there are, where, and how much of the image
they carry.

    <tet env>/bin/python -I saturation.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out DIR
        [--split test] [--views N] [--size 400] [--backend cuda --build-dir DIR | --backend torch]

Each tet's optical thickness tau = sigma s, s its size (refine.tet_scale, the edge of the regular tet of its volume,
the size "tau" density takes), sigma tetref's softplus of the saved raw density. Saturated: tau over 20 and over 50;
clamped: sigma at exp(30) (fit.py's log clamp, to float32). Where: each tet's centroid in the scene's carved hull
(hull.scene_hull, the reference's 128^3 grid), in its margin (dilated by hull.MARGIN_VOXELS, the refinement's
region) or outside both (floaters). Visible: each tet's render weight summed over the split's views, sum over its
segments of T_k (1 - exp(-tau_k)) in pixels; from the trainer's Composite with every tet's colour 1 and background 0,
as d(image)/d(colour), so the weights are the renderer's own (pixel centres, no jitter; cameras only, no photo is
read). Per class: the tets, those with a weight of at least 0.01 and 1 pixel, and their share of the split's total
weight. OUT/saturation.json; prints a summary line. Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402
import hull  # noqa: E402
import refine  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-saturation-1"
CLAMP_SIGMA = math.exp(30.0)  # fit.py Fit.sigma's clamp in log density
TAU_LEVELS = (10.0, 20.0, 50.0)
VISIBLE = (0.01, 1.0)  # pixels of summed weight
QUANTILES = (0.5, 0.9, 0.99, 0.999, 1.0)


def softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def classes(scene_dir: Path, centroids: np.ndarray) -> np.ndarray:
    """[T] 0 in the carved hull, 1 in its margin, 2 outside."""
    n = hull.GRID
    carved = hull.scene_hull(scene_dir, n)
    region = hull.dilate(carved, n, hull.MARGIN_VOXELS)
    out = np.full(len(centroids), 2, np.int8)
    out[hull.lookup(region, n, centroids)] = 1
    out[hull.lookup(carved, n, centroids)] = 0
    return out


def view_weights(mesh: dict, sigma, camera: dict, backend: str):
    """[T] each tet's render weight summed over the view's pixels, and the view's [H, W] opacity."""
    import torch
    import trainer
    from tetref import vectorized as tv
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, sigma.dtype, sigma.device)
    boxes = tv.screen_boxes(mesh, w2c, K, W, H)
    rgb = torch.ones(len(sigma), 3, dtype=sigma.dtype, device=sigma.device, requires_grad=True)
    img = trainer.Composite.apply(sigma, rgb, mesh["normals"].contiguous(), mesh["offsets"].contiguous(),
                                  mesh["heights"].contiguous(), origin.contiguous(), dirs.contiguous(), boxes, W, H,
                                  0.0, backend)
    (grad,) = torch.autograd.grad(img[..., 0].sum(), rgb)
    return grad[:, 0].detach(), img[..., 0].detach()


def weights(vertices: np.ndarray, tets: np.ndarray, raw: np.ndarray, split, views: list, backend: str,
            device: str) -> tuple:
    """[T] float64 summed weights over the views, and the views' mean opacity."""
    import torch
    import trainer
    mesh = trainer.prepare(torch.as_tensor(vertices), torch.as_tensor(tets, dtype=torch.long), device=device)
    sigma = torch.nn.functional.softplus(torch.as_tensor(raw, dtype=torch.float32, device=device)).contiguous()
    total = torch.zeros(len(tets), dtype=torch.float64, device=device)
    alpha = []
    for i in views:
        w, a = view_weights(mesh, sigma, tetloop.camera(split, i), backend)
        total += w.double()
        alpha.append(float(a.double().mean()))
    return total.cpu().numpy(), float(np.mean(alpha)) if alpha else 0.0


def summary(mask: np.ndarray, w: np.ndarray, total_weight: float) -> dict:
    out = {"tets": int(mask.sum()), "weight_share": float(w[mask].sum() / total_weight) if total_weight > 0 else 0.0}
    for v in VISIBLE:
        out[f"visible_{v:g}px"] = int((mask & (w >= v)).sum())
    return out


def analyse(scene_dir: Path, mesh_path: Path, model_path: Path, split_name: str = "test", views: int | None = None,
            size: int = blender.SIZE, backend: str = "torch", device: str = "cpu") -> dict:
    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    raw = np.asarray(arrays["density"], np.float32)
    sigma = softplus(raw)
    s = refine.tet_scale(mesh.vertices, mesh.tets)
    tau = sigma * s
    where = classes(scene_dir, refine.centroids(mesh.vertices, mesh.tets))
    split = blender.load_split(scene_dir, split_name, size, with_images=False)
    n = len(split.names)
    pick = list(range(n)) if views is None or views >= n else np.linspace(0, n - 1, views).round().astype(int).tolist()
    w, mean_alpha = weights(mesh.vertices, mesh.tets, raw, split, pick, backend, device)
    total_weight = float(w.sum())
    clamped = sigma >= float(np.float32(CLAMP_SIGMA)) * (1 - 1e-6)
    groups = {"all": np.ones(len(tau), bool)}
    groups.update({f"tau_over_{t:g}": tau > t for t in TAU_LEVELS})
    groups["clamped"] = clamped
    report = {"format": FORMAT, "scene": Path(scene_dir).name, "model": model_path.name, "tets": int(len(tau)),
              "split": split_name, "views": len(pick), "size": size, "backend": backend,
              "mean_opacity": mean_alpha, "total_weight_px": total_weight,
              "sigma_max": float(sigma.max()), "clamp_sigma": float(np.float32(CLAMP_SIGMA)),
              "tau_quantiles": {f"{q:g}": float(np.quantile(tau, q)) for q in QUANTILES},
              "classes": ["hull", "margin", "outside"]}
    for name, mask in groups.items():
        report[name] = {c: summary(mask & (where == k), w, total_weight)
                        for k, c in enumerate(report["classes"])}
        report[name]["any"] = summary(mask, w, total_weight)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--views", type=int)
    ap.add_argument("--size", type=int, default=blender.SIZE)
    ap.add_argument("--backend", choices=("cuda", "torch"), default="cuda")
    ap.add_argument("--build-dir")
    args = ap.parse_args(argv)
    if args.backend == "cuda" and not args.build_dir:
        print("saturation: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    try:
        device = "cpu"
        if args.backend == "cuda":
            import trainer
            built = Path(args.build_dir) / "build.json"
            if not built.exists():
                trainer.build(args.build_dir)
            trainer.load_extension(args.build_dir)
            device = "cuda"
        rep = analyse(Path(args.scene_dir), Path(args.mesh), Path(args.model), args.split, args.views, args.size,
                      args.backend, device)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "saturation.json").write_text(json.dumps(rep, indent=1))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"saturation: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: {c: rep[k][c]["tets"] for c in ("hull", "margin", "outside")}
                      for k in ("tau_over_20", "tau_over_50", "clamped")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
