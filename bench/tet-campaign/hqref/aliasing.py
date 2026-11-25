"""How much of the edge error is aliasing? (Book, 2026-11-23.) logd's densities are sharp, so tet boundaries render
hard at the pixel centres every score samples, while Blender's photos are anti-aliased (rendered at 800 px and
box-averaged to 400). This renders a fitted model on test views at k x k supersampling and scores each against the
photos in errsplit's classes: if the edges gain much from 1 x 1 to 2 x 2 and 4 x 4, that much of their error is
the centre sample, not the geometry. A scoring-only study: its numbers go under reports/, never into a round.

    <tet env>/bin/python -I aliasing.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out DIR
        [--factors 1,2,4] [--views 50] [--backend cuda --build-dir DIR | --backend torch]
        [--split test | --split train --holdout 5,15,... --subset fitted|heldout]

Each factor k renders every view k^2 times with the trainer's Composite (forward only), every pixel's ray through
the same stratified sub-pixel point ((i + 0.5) / k - 0.5, (j + 0.5) / k - 0.5) of its pixel (trainer.jittered_rays,
the training jitter's rays, with the screen boxes widened as in training); each render is clamped to [0, 1] and
the k^2 are box-averaged, as the photos were. k = 1 is the pixel centres, score.py's sampling (its PSNR is the
score's on the same views, to the trainer's agreement with tetref). --views test views evenly spread over the
split. Per factor: errsplit.split's mean per-view PSNR and per class the error share and PSNR, and each one's
change from k = 1. With --split train (MEMO-edges.md's free check: is train's PSNR at the pixel centres held down by
the jittered training?), the views are the fitted ones or the held-out ones (--holdout, the fit's), evenly spread
as on test. OUT/aliasing.json; prints a summary line. Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402
import errsplit  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-aliasing-1"


def offsets(k: int) -> list:
    """The k x k stratified sub-pixel points (dx, dy), each in (-0.5, 0.5)."""
    c = [(i + 0.5) / k - 0.5 for i in range(k)]
    return [(dx, dy) for dy in c for dx in c]


def render_at(mesh: dict, sigma, sh, camera: dict, offset: tuple, backend: str):
    """[H, W, 3] clamped to [0, 1]: every pixel's ray through its centre plus offset (dx, dy), background white."""
    import torch
    import trainer
    from tetref import spec
    from tetref import vectorized as tv
    W, H = int(camera["width"]), int(camera["height"])
    off = torch.empty(H, W, 2, dtype=torch.float64)
    off[..., 0], off[..., 1] = offset
    origin, dirs, w2c, K = trainer.jittered_rays(camera, off, sigma.dtype, sigma.device)
    boxes = trainer.widened(tv.screen_boxes(mesh, w2c, K, W, H), W, H)
    with torch.no_grad():
        rgb = tv.colors(mesh, sh, origin)
        img = trainer.Composite.apply(sigma, rgb.contiguous(), mesh["normals"].contiguous(),
                                      mesh["offsets"].contiguous(), mesh["heights"].contiguous(), origin.contiguous(),
                                      dirs.contiguous(), boxes, W, H, float(spec.BACKGROUND), backend)
    return img.clamp(0.0, 1.0)


def supersampled(mesh: dict, sigma, sh, camera: dict, k: int, backend: str) -> np.ndarray:
    acc = None
    for o in offsets(k):
        img = render_at(mesh, sigma, sh, camera, o, backend).double()
        acc = img if acc is None else acc + img
    return (acc / (k * k)).cpu().numpy()


def analyse(scene_dir: Path, mesh_path: Path, model_path: Path, factors=(1, 2, 4), views: int = 50,
            backend: str = "torch", device: str = "cpu", split_name: str = "test", holdout=(),
            subset: str = "fitted") -> dict:
    import torch
    import trainer
    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    if "sh" not in arrays:
        raise ValueError(f"{model_path}: aliasing takes the tet colour layout (sh)")
    if 1 not in factors:
        raise ValueError("factors must include 1, the score's sampling")
    size = int(meta["recipe"]["size"])
    tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long), device=device)
    sigma = torch.nn.functional.softplus(torch.as_tensor(np.asarray(arrays["density"], np.float32),
                                                         device=device)).contiguous()
    sh = torch.as_tensor(np.asarray(arrays["sh"], np.float32), device=device)
    if split_name not in ("test", "train") or subset not in ("fitted", "heldout"):
        raise ValueError("split is test or train; subset fitted or heldout")
    split = blender.load_split(scene_dir, split_name, size)
    pool = list(range(len(split.names)))
    if split_name == "train":
        held = set(holdout)
        pool = [i for i in pool if (i in held) == (subset == "heldout")]
        if not pool:
            raise ValueError(f"no {subset} train views")
    n = len(pool)
    idx = [pool[j] for j in sorted(set(np.linspace(0, n - 1, min(views, n)).round().astype(int).tolist()))]
    names = [split.names[i] for i in idx]
    photos = np.stack([split.images[i] for i in idx]).astype(np.float64) / 255.0
    amap = errsplit.alphas(scene_dir, split_name, size, names)
    alphas = np.stack([amap[nm] for nm in names])
    report = {"format": FORMAT, "scene": Path(scene_dir).name, "model": model_path.name, "size": size,
              "split": split_name, "subset": subset if split_name == "train" else None,
              "views": [Path(nm).stem for nm in names], "backend": backend, "factors": {}}
    for k in factors:
        renders = np.stack([supersampled(tm, sigma, sh, tetloop.camera(split, i), k, backend) for i in idx])
        res = errsplit.split(photos, renders, alphas)
        res.pop("per_view")
        report["factors"][str(k)] = res
    base = report["factors"]["1"]
    for k, res in report["factors"].items():
        res["change"] = {"psnr": res["psnr"] - base["psnr"],
                         "classes": {c: {"psnr": (None if res["classes"][c]["psnr"] is None
                                                  or base["classes"][c]["psnr"] is None
                                                  else res["classes"][c]["psnr"] - base["classes"][c]["psnr"]),
                                         "gain_db": res["classes"][c]["gain_db"] - base["classes"][c]["gain_db"]}
                                     for c in errsplit.CLASSES}}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--factors", default="1,2,4")
    ap.add_argument("--views", type=int, default=50)
    ap.add_argument("--backend", choices=("cuda", "torch"), default="cuda")
    ap.add_argument("--build-dir")
    ap.add_argument("--split", choices=("test", "train"), default="test")
    ap.add_argument("--holdout", default="", help="the fit's held-out train view indices (with --split train)")
    ap.add_argument("--subset", choices=("fitted", "heldout"), default="fitted")
    args = ap.parse_args(argv)
    if args.backend == "cuda" and not args.build_dir:
        print("aliasing: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    try:
        factors = tuple(int(v) for v in args.factors.split(","))
        if any(k < 1 for k in factors):
            raise ValueError("factors are positive integers")
        device = "cpu"
        if args.backend == "cuda":
            import trainer
            if not (Path(args.build_dir) / "build.json").exists():
                trainer.build(args.build_dir)
            trainer.load_extension(args.build_dir)
            device = "cuda"
        rep = analyse(Path(args.scene_dir), Path(args.mesh), Path(args.model), factors, args.views, args.backend,
                      device, args.split, [int(v) for v in args.holdout.split(",") if v], args.subset)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "aliasing.json").write_text(json.dumps(rep, indent=1))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"aliasing: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: {"psnr": round(r["psnr"], 3), "change": round(r["change"]["psnr"], 3),
                          **{c: round(r["classes"][c]["psnr"], 2) for c in errsplit.CLASSES
                             if r["classes"][c]["psnr"] is not None}}
                      for k, r in rep["factors"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
