"""Is r_0's dark brick band view-dependent shading or missing coverage? (Book, 2026-11-23; MEMO-capacity.md lever 2.)
Every lego fit renders the left brick band of test view r_0 darker than its photo (about -0.03, -0.04, -0.05 in
R, G, B), at either SH1 rate. This check finds the same surface in the train views and compares the error there:
fitted on the fitted views and missed on the held-out ones means a specular lobe degree-1 SH cannot interpolate;
missed on both means coverage or geometry. No test photo is read: the anchor view gives only its pose.

    <tet env>/bin/python -I band_check.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out DIR
        [--anchor test/r_0] [--box 100,130,135,370] [--near 8] [--max-angle 45] [--band-pixel 0.5]
        [--backend cuda --build-dir DIR | --backend torch]

1. The band's tets: the anchor camera (its pose, from the split's transforms) and the pixel box x0,y0,x1,y1 (end
   exclusive) at the fit's size; each tet's render weight inside the box (the trainer's Composite, d(box sum)/d
   colour at colour 1, background 0); the band is the heaviest tets that carry BAND_MASS of the box's weight.
2. The views: the held-out train views (fit.HOLDOUT) and the --near fitted train views closest to the anchor's
   direction (the angle between the camera centres seen from the scene's origin).
3. Per view: the render (background white, clamped) against the photo; the band's pixels are those the band's
   tets cover with weight at least --band-pixel (BAND_PIXEL; rendered with the band's indicator as colour), on the object
   (photo alpha at least ALPHA_OBJECT). There: the pixel count, the mean of render - photo per channel, the MSE;
   and the same bias and MSE over the rest of the object (band weight under 0.05), for scale.
4. Summaries for the held-out and the fitted views, all of them and those within --max-angle: pixel-weighted mean
   bias and MSE on the band, and the band MSE over the rest's.
OUT/band_check.json; prints a summary line. Exit status: 0 written, 1 failed, 2 usage.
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
import errsplit  # noqa: E402
import haze  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-band-check-1"
BAND_MASS = 0.9
BAND_PIXEL = 0.5
ALPHA_OBJECT = 0.5


def box_weights(mesh: dict, sigma, camera: dict, box: tuple, backend: str):
    """[T] each tet's render weight summed over the pixel box (x0, y0, x1, y1), end exclusive."""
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
    x0, y0, x1, y1 = box
    (grad,) = torch.autograd.grad(img[y0:y1, x0:x1, 0].sum(), rgb)
    return grad[:, 0].detach()


def band_tets(weights) -> np.ndarray:
    """The heaviest tets that carry BAND_MASS of the weight: a [T] bool mask."""
    w = weights.double().cpu().numpy()
    order = np.argsort(-w)
    cum = np.cumsum(w[order])
    k = int(np.searchsorted(cum, BAND_MASS * cum[-1])) + 1 if cum[-1] > 0 else 0
    out = np.zeros(len(w), bool)
    out[order[:k]] = True
    return out


def angle_deg(c2w_a: np.ndarray, c2w_b: np.ndarray) -> float:
    a, b = c2w_a[:3, 3], c2w_b[:3, 3]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def view_stats(render: np.ndarray, photo: np.ndarray, alpha: np.ndarray, band_map: np.ndarray,
               band_pixel: float = BAND_PIXEL) -> dict:
    obj = alpha >= ALPHA_OBJECT
    band = obj & (band_map >= band_pixel)
    rest = obj & ~(band_map >= 0.05)
    err = ((render - photo) ** 2).mean(axis=2)
    d = render - photo
    return {"band_pixels": int(band.sum()), "rest_pixels": int(rest.sum()),
            "band_bias": d[band].mean(0).tolist() if band.any() else None,
            "band_mse": float(err[band].mean()) if band.any() else None,
            "rest_bias": d[rest].mean(0).tolist() if rest.any() else None,
            "rest_mse": float(err[rest].mean()) if rest.any() else None,
            "_sums": (int(band.sum()), d[band].sum(0), float(err[band].sum()), int(rest.sum()), float(err[rest].sum()))}


def pooled(rows: list) -> dict:
    n = sum(r["_sums"][0] for r in rows)
    m = sum(r["_sums"][3] for r in rows)
    if not n:
        return {"views": len(rows), "band_pixels": 0}
    bias = sum(r["_sums"][1] for r in rows) / n
    band_mse = sum(r["_sums"][2] for r in rows) / n
    rest_mse = sum(r["_sums"][4] for r in rows) / m if m else None
    return {"views": len(rows), "band_pixels": n, "band_bias": [float(x) for x in bias], "band_mse": band_mse,
            "rest_mse": rest_mse, "band_over_rest": band_mse / rest_mse if rest_mse else None,
            "band_psnr": -10 * math.log10(band_mse) if band_mse > 0 else None}


def analyse(scene_dir: Path, mesh_path: Path, model_path: Path, anchor: str = "test/r_0",
            box: tuple = (100, 130, 135, 370), near: int = 8, max_angle: float = 45.0, backend: str = "torch",
            device: str = "cpu", holdout=None, band_pixel: float = BAND_PIXEL) -> dict:
    import torch
    import trainer
    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    if "sh" not in arrays:
        raise ValueError(f"{model_path}: band_check takes the tet colour layout (sh)")
    size = int(meta["recipe"]["size"])
    split_a, name_a = anchor.split("/", 1)
    poses = blender.load_split(scene_dir, split_a, size, with_images=False)  # the anchor's pose only
    ia = [Path(n).stem for n in poses.names].index(name_a)
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= size and 0 <= y0 < y1 <= size):
        raise ValueError(f"box {box} is not inside the {size} px image")
    tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long), device=device)
    raw = torch.as_tensor(np.asarray(arrays["density"], np.float32), device=device)
    sh = torch.as_tensor(np.asarray(arrays["sh"], np.float32), device=device)
    sigma = torch.nn.functional.softplus(raw).contiguous()
    band = band_tets(box_weights(tm, sigma, tetloop.camera(poses, ia), box, backend))
    band_t = torch.as_tensor(band, device=device)
    train = blender.load_split(scene_dir, "train", size)
    n = len(train.names)
    held = [i for i in (haze.HOLDOUT if holdout is None else holdout) if i < n]
    angles = {i: angle_deg(poses.c2w[ia], train.c2w[i]) for i in range(n)}
    fitted = sorted((i for i in range(n) if i not in set(held)), key=lambda i: angles[i])[:near]
    amap = errsplit.alphas(scene_dir, "train", size, [train.names[i] for i in held + fitted])
    report = {"format": FORMAT, "scene": Path(scene_dir).name, "model": model_path.name, "anchor": anchor,
              "box": list(box), "band_tets": int(band.sum()), "band_pixel": band_pixel, "max_angle": max_angle,
              "views": {}}
    groups = {"heldout": [], "fitted": []}
    for group, idx in (("heldout", held), ("fitted", fitted)):
        for i in idx:
            cam = tetloop.camera(train, i)
            rgb = haze.tet_colours(tm, sh, cam)
            render = haze.composite(tm, sigma, rgb, cam, 1.0, backend).clamp(0, 1).double().cpu().numpy()
            band_map = haze.composite(tm, sigma, band_t[:, None].expand(-1, 3).to(sigma.dtype), cam, 0.0,
                                      backend)[..., 0].double().cpu().numpy()
            photo = train.images[i].astype(np.float64) / 255.0
            row = view_stats(render, photo, amap[train.names[i]], band_map, band_pixel)
            row["angle"] = angles[i]
            row["group"] = group
            groups[group].append(row)
            report["views"][Path(train.names[i]).stem] = {k: v for k, v in row.items() if k != "_sums"}
    for group, rows in groups.items():
        report[group] = {"all": pooled(rows), "near": pooled([r for r in rows if r["angle"] <= max_angle])}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor", default="test/r_0")
    ap.add_argument("--box", default="100,130,135,370")
    ap.add_argument("--near", type=int, default=8)
    ap.add_argument("--max-angle", type=float, default=45.0)
    ap.add_argument("--band-pixel", type=float, default=BAND_PIXEL)
    ap.add_argument("--backend", choices=("cuda", "torch"), default="cuda")
    ap.add_argument("--build-dir")
    args = ap.parse_args(argv)
    if args.backend == "cuda" and not args.build_dir:
        print("band_check: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    try:
        box = tuple(int(v) for v in args.box.split(","))
        if len(box) != 4:
            raise ValueError("--box is x0,y0,x1,y1")
        device = "cpu"
        if args.backend == "cuda":
            import trainer
            if not (Path(args.build_dir) / "build.json").exists():
                trainer.build(args.build_dir)
            trainer.load_extension(args.build_dir)
            device = "cuda"
        rep = analyse(Path(args.scene_dir), Path(args.mesh), Path(args.model), args.anchor, box, args.near,
                      args.max_angle, args.backend, device, band_pixel=args.band_pixel)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "band_check.json").write_text(json.dumps(rep, indent=1))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"band_check: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({g: {k: rep[g]["near"].get(k) for k in ("views", "band_pixels", "band_bias", "band_over_rest")}
                      for g in ("heldout", "fitted")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
