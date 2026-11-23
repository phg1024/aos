"""The haze outside the hull (Book, 2026-11-23): refine-js-logd-lego's tets outside the carved hull and its margin carry
8.5% of the test renders' weight, all of it at low optical thickness. Harmless near-white over a white background,
or an error source? Held-out and train views only, never a test photo.

    <tet env>/bin/python -I haze.py --scene-dir DIR --fit LABEL MESH.npz MODEL.npz [--fit ...] --out DIR
        [--train-views 20] [--backend cuda --build-dir DIR | --backend torch]

Tets by centroid as saturation.py: hull, margin (dilated by hull.MARGIN_VOXELS), outside. Views: the held-out train
views (fit.HOLDOUT, r_5 ... r_95) and --train-views fitted train views spread over the rest, reported apart (the
fitted ones were trained on). Every image is the trainer's Composite, forward only (its forward is judged against
tetref's image: calibrate.py, fit.py's crosscheck), with each tet's colour at its view direction (tetref's
tv.colors, "tet" layout only) and pixel centres:
1. haze, per view: rendered with background 0 and as colours the outside tets' indicator per white-distance bin
   (the colour's largest channel gap below 1, clamped to [0, 1]: under 0.02, 0.02 to 0.1, over 0.1), so each pixel's
   channels are the outside weight in each bin; and with the outside tets' white distance, the hull's and the
   margin's indicators, so H_p (the outside weight), D_p (the darkening it brings: sum of weight times white
   distance) and the other classes' weights. Totals per bin and class.
2. against the error: the full render (background white, clamped to [0, 1]) against the photo, in errsplit's pixel
   classes (outside, edges, inside: errsplit.classes on the photo and its alpha): errsplit.split's mean per-view
   PSNR and per class error share and PSNR; per class the mean H_p and D_p, and the pixel and error shares where
   D_p > DARK.
3. the ablation: the same with the outside tets' density at 0 ("zero") and with their colour white ("white"):
   each one's PSNR and per-class PSNR and error share, and the change from the base.
OUT/haze.json; prints a summary line. Exit status: 0 written, 1 failed, 2 usage.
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
import refine  # noqa: E402
import saturation  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-haze-1"
HOLDOUT = list(range(5, 100, 10))  # fit.HOLDOUT
WHITE_BINS = (0.02, 0.1)  # white-distance bin edges
BIN_NAMES = ("near_white", "light", "dark")
DARK = 0.02  # D_p over this: haze that darkens the pixel visibly
CLASSES = ("hull", "margin", "outside")


def composite(mesh: dict, sigma, rgb, camera: dict, background: float, backend: str):
    """[H, W, 3]: the trainer's composite of per-tet colours rgb [T, 3], forward only."""
    import torch
    import trainer
    from tetref import vectorized as tv
    W, H = int(camera["width"]), int(camera["height"])
    origin, dirs, w2c, K = tv.camera_rays(camera, sigma.dtype, sigma.device)
    boxes = tv.screen_boxes(mesh, w2c, K, W, H)
    with torch.no_grad():
        return trainer.Composite.apply(sigma, rgb.contiguous(), mesh["normals"].contiguous(),
                                       mesh["offsets"].contiguous(), mesh["heights"].contiguous(),
                                       origin.contiguous(), dirs.contiguous(), boxes, W, H, float(background), backend)


def tet_colours(mesh: dict, sh, camera: dict):
    """[T, 3] each tet's colour at the camera (tetref's "tet" layout)."""
    import torch
    from tetref import vectorized as tv
    origin, _, _, _ = tv.camera_rays(camera, sh.dtype, sh.device)
    with torch.no_grad():
        return tv.colors(mesh, sh, origin)


def white_distance(rgb):
    return (1.0 - rgb.clamp(0.0, 1.0)).amax(dim=-1)


def view_images(mesh: dict, raw, sh, where, camera: dict, backend: str) -> dict:
    """The view's base, zero and white renders [H, W, 3] in [0, 1], and its haze maps [H, W] (numpy float64)."""
    import torch
    sigma = torch.nn.functional.softplus(raw).contiguous()
    out_t = where == 2
    o = out_t.to(raw.dtype)
    rgb = tet_colours(mesh, sh, camera)
    dist = white_distance(rgb)
    bins = torch.stack([o * (dist < WHITE_BINS[0]), o * ((dist >= WHITE_BINS[0]) & (dist < WHITE_BINS[1])),
                        o * (dist >= WHITE_BINS[1])], -1).to(raw.dtype)
    by_bin = composite(mesh, sigma, bins, camera, 0.0, backend)
    other = torch.stack([o * dist, (where == 0).to(raw.dtype), (where == 1).to(raw.dtype)], -1)
    maps = composite(mesh, sigma, other, camera, 0.0, backend)
    base = composite(mesh, sigma, rgb, camera, 1.0, backend)
    zero = composite(mesh, torch.where(out_t, torch.zeros_like(sigma), sigma).contiguous(), rgb, camera, 1.0,
                     backend)
    white = composite(mesh, sigma, torch.where(out_t[:, None], torch.ones_like(rgb), rgb), camera, 1.0, backend)

    def np64(t):
        return t.double().cpu().numpy()
    return {"base": np64(base.clamp(0, 1)), "zero": np64(zero.clamp(0, 1)), "white": np64(white.clamp(0, 1)),
            "bins": np64(by_bin), "H": np64(by_bin.sum(-1)), "D": np64(maps[..., 0]), "hull": np64(maps[..., 1]),
            "margin": np64(maps[..., 2])}


def diff(a, b):
    return None if a is None or b is None else a - b


def summarise(photos, alphas, images) -> dict:
    """One view set: photos [N, H, W, 3], alphas [N, H, W], images a list of view_images dicts."""
    stacks = {k: np.stack([im[k] for im in images]) for k in ("base", "zero", "white")}
    res = {k: errsplit.split(photos, stacks[k], alphas) for k in stacks}
    for r in res.values():
        r.pop("per_view")
    out = {"views": len(images), "base": res["base"]}
    for k in ("zero", "white"):
        out[k] = res[k]
        out[f"{k}_change"] = {"psnr": res[k]["psnr"] - res["base"]["psnr"],
                              "classes": {c: {"psnr": diff(res[k]["classes"][c]["psnr"],
                                                           res["base"]["classes"][c]["psnr"]),
                                              "error_share": res[k]["classes"][c]["error_share"]
                                              - res["base"]["classes"][c]["error_share"]}
                                          for c in errsplit.CLASSES}}
    bins = np.stack([im["bins"] for im in images]).reshape(-1, len(BIN_NAMES)).sum(0)
    weight = {c: float(np.sum([im[c].sum() for im in images])) for c in ("hull", "margin")}
    weight["outside"] = float(bins.sum())
    total = sum(weight.values())
    out["weight_px"] = weight
    out["weight_share"] = {c: weight[c] / total if total else 0.0 for c in CLASSES}
    out["outside_by_white_distance"] = {n: float(b / bins.sum()) if bins.sum() else 0.0 for n, b in zip(BIN_NAMES, bins)}
    out["outside_darkening_px"] = float(np.sum([im["D"].sum() for im in images]))
    per = {c: {"pixels": 0, "H": 0.0, "D": 0.0, "dark_pixels": 0, "dark_sse": 0.0, "sse": 0.0} for c in errsplit.CLASSES}
    for k, im in enumerate(images):
        cls = errsplit.classes(photos[k], alphas[k])
        err = ((im["base"] - photos[k]) ** 2).mean(axis=2)
        dark = im["D"] > DARK
        for i, c in enumerate(errsplit.CLASSES):
            m = cls == i
            p = per[c]
            p["pixels"] += int(m.sum())
            p["H"] += float(im["H"][m].sum())
            p["D"] += float(im["D"][m].sum())
            p["dark_pixels"] += int((m & dark).sum())
            p["dark_sse"] += float(err[m & dark].sum())
            p["sse"] += float(err[m].sum())
    all_sse = sum(p["sse"] for p in per.values())
    out["haze_by_pixel_class"] = {c: {"mean_H": p["H"] / p["pixels"] if p["pixels"] else 0.0,
                                      "mean_D": p["D"] / p["pixels"] if p["pixels"] else 0.0,
                                      "dark_pixel_share": p["dark_pixels"] / p["pixels"] if p["pixels"] else 0.0,
                                      "dark_error_share": p["dark_sse"] / all_sse if all_sse else 0.0}
                                  for c, p in per.items()}
    return out


def analyse(scene_dir: Path, mesh_path: Path, model_path: Path, train_views: int = 20, backend: str = "torch",
            device: str = "cpu", holdout=None) -> dict:
    import torch
    import trainer
    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    if "sh" not in arrays:
        raise ValueError(f"{model_path}: haze takes the tet colour layout (sh), not {sorted(arrays)}")
    size = int(meta["recipe"]["size"])
    where = torch.as_tensor(saturation.classes(scene_dir, refine.centroids(mesh.vertices, mesh.tets)), device=device)
    tm = trainer.prepare(torch.as_tensor(mesh.vertices), torch.as_tensor(mesh.tets, dtype=torch.long), device=device)
    raw = torch.as_tensor(np.asarray(arrays["density"], np.float32), device=device)
    sh = torch.as_tensor(np.asarray(arrays["sh"], np.float32), device=device)
    split = blender.load_split(scene_dir, "train", size)
    n = len(split.names)
    held = [i for i in (HOLDOUT if holdout is None else holdout) if i < n]
    rest = [i for i in range(n) if i not in set(held)]
    fitted = [rest[j] for j in np.linspace(0, len(rest) - 1, min(train_views, len(rest))).round().astype(int)]
    amap = errsplit.alphas(scene_dir, "train", size, [split.names[i] for i in held + fitted])
    report = {"model": model_path.name, "mesh": mesh_path.name, "tets": int(len(mesh.tets)), "size": size,
              "tets_by_class": {c: int((where == k).sum()) for k, c in enumerate(CLASSES)}}
    for name, idx in (("heldout", held), ("train", fitted)):
        images = [view_images(tm, raw, sh, where, tetloop.camera(split, i), backend) for i in idx]
        photos = np.stack([split.images[i] for i in idx]).astype(np.float64) / 255.0
        alphas = np.stack([amap[split.names[i]] for i in idx])
        report[name] = summarise(photos, alphas, images)
        report[name]["names"] = [Path(split.names[i]).stem for i in idx]
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--fit", nargs=3, action="append", required=True, metavar=("LABEL", "MESH", "MODEL"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-views", type=int, default=20)
    ap.add_argument("--backend", choices=("cuda", "torch"), default="cuda")
    ap.add_argument("--build-dir")
    args = ap.parse_args(argv)
    if args.backend == "cuda" and not args.build_dir:
        print("haze: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    if len({f[0] for f in args.fit}) != len(args.fit):
        print("haze: --fit labels must differ", file=sys.stderr)
        return 2
    try:
        device = "cpu"
        if args.backend == "cuda":
            import trainer
            if not (Path(args.build_dir) / "build.json").exists():
                trainer.build(args.build_dir)
            trainer.load_extension(args.build_dir)
            device = "cuda"
        report = {"format": FORMAT, "scene": Path(args.scene_dir).name, "backend": args.backend,
                  "white_bins": list(WHITE_BINS), "dark": DARK, "fits": {}}
        for label, mesh, model in args.fit:
            report["fits"][label] = analyse(Path(args.scene_dir), Path(mesh), Path(model), args.train_views,
                                            args.backend, device)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "haze.json").write_text(json.dumps(report, indent=1))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"haze: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({label: {s: {"psnr": round(r[s]["base"]["psnr"], 3),
                                  "zero_change": round(r[s]["zero_change"]["psnr"], 3),
                                  "white_change": round(r[s]["white_change"]["psnr"], 3),
                                  "outside_share": round(r[s]["weight_share"]["outside"], 4)}
                              for s in ("heldout", "train")}
                      for label, r in report["fits"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
