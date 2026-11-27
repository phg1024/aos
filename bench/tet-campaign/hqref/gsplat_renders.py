"""gsplat's own renders of the views score.py splits, for errsplit (Book, 2026-11-26, after the rimcheck: the same
classes and masks on gsplat's train, held-out and test views as on ours). Render only: a model train_blender.py
--visuals saved, at its recorded size, SH degree and recipe, through the trainer's own rasterize(), as
render_gaussians.py renders it. Nothing is fitted and nothing is written outside OUT.

    <gsplat env>/bin/python -I gsplat_renders.py MODEL.npz --scene-dir DIR --out DIR
        [--train-views 25] [--holdout 5,15,...,95] [--test-views N]

OUT/test.npz, OUT/train.npz and OUT/heldout.npz in score.py's split-renders layout ("names" as blender.load_split
names them, "images" uint8 as visuals.to_uint8 rounds), so errsplit.py reads them as it reads ours (--split test
for test.npz, --split train for the others). The views are score.py's: every test view (or the first --test-views),
the first --train-views train views outside --holdout, and the --holdout views. gsplat fitted every train view, so
its "held-out" views are fitted ones: they are there to compare with ours view for view. OUT/renders.json: per
split the views, their names, mean PSNR and SSIM and per-view PSNR (score.py's, against the uint8 photo), and the
model's meta. shN is stored as float16, so a render is close to the trainer's, not bit-equal. OUT must not exist.
Exit status: 0 rendered, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))
sys.path.insert(0, str(HERE.parent / "phase0" / "gsplat"))

import blender  # noqa: E402
import quality  # noqa: E402
import visuals  # noqa: E402

HOLDOUT = list(range(5, 100, 10))  # fit.HOLDOUT, the arms' held-out train views
FORMAT = "aos-ch13-hqref-gsplat-renders-1"


def split_views(n_train: int, holdout, train_views: int | None) -> tuple:
    """(fitted train indices, held-out indices) as score.score picks them: the first train_views train views
    outside holdout (all with None), and the held-out views in order."""
    held = sorted(set(holdout))
    fitted = [i for i in range(n_train) if i not in set(held)]
    return (fitted if train_views is None else fitted[:train_views]), [i for i in held if i < n_train]


def write_splits(scene_dir: Path, size: int, out: Path, render, holdout=HOLDOUT, train_views: int | None = 25,
                 test_views: int | None = None) -> dict:
    """render(data, i) -> [H, W, 3] float in [0, 1], view i of a blender split. Writes the three npz files and
    returns the per-split summary."""
    out.mkdir(parents=True)
    summary = {}
    train = blender.load_split(scene_dir, "train", size)
    fitted, held = split_views(len(train.names), holdout, train_views)
    test = blender.load_split(scene_dir, "test", size)
    tests = list(range(len(test.names)))[:test_views]
    for name, data, index in (("test", test, tests), ("train", train, fitted), ("heldout", train, held)):
        imgs, psnrs, ssims = [], [], []
        for i in index:
            img = np.clip(np.asarray(render(data, i), np.float64), 0.0, 1.0)
            gt = data.images[i].astype(np.float64) / 255.0
            psnrs.append(quality.psnr(img, gt))
            ssims.append(quality.ssim(img, gt))
            imgs.append(visuals.to_uint8(img))
        with open(out / f"{name}.npz", "wb") as f:
            np.savez(f, names=np.array([data.names[i] for i in index]), images=np.stack(imgs))
        summary[name] = {"views": len(index), "names": [Path(data.names[i]).stem for i in index],
                         "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)), "psnr_per_view": psnrs}
    return summary


def gsplat_renderer(model: Path, scene_dir: Path):
    """(size, meta, render) for a train_blender.py --visuals model: its K must be the scene's at its size."""
    import torch
    import train_blender
    from gsplat import csrc  # noqa: F401 - the extension built at install; never the JIT fallback
    from gsplat import rasterization
    params, meta = visuals.load_model(model)
    size = int(meta["size"])
    for split in ("train", "test"):
        K = blender.load_split(scene_dir, split, size, with_images=False).K
        if not np.allclose(K, np.asarray(meta["K"]), rtol=0, atol=1e-9):
            raise ValueError(f"the scene's {split} intrinsics {K.tolist()} are not the model's {meta['K']}")
    dev = torch.device("cuda")
    f32 = dict(dtype=torch.float32, device=dev)
    recipe = meta["recipe"]
    tensors = {k: torch.as_tensor(v, **f32) for k, v in params.items()}
    options = train_blender.raster_options(recipe, cameras=1)
    options["backgrounds"] = torch.as_tensor(options["backgrounds"], **f32)

    def render(data, i):
        K = torch.as_tensor(data.K, **f32)[None]
        w2c = torch.as_tensor(data.w2c[i:i + 1], **f32)
        with torch.no_grad():
            img = train_blender.rasterize(rasterization, tensors, w2c, K, size, meta["sh_degree"], recipe, options)
        return img[0].clamp(0.0, 1.0)[0].double().cpu().numpy()
    return size, meta, render


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-views", type=int, default=25)
    ap.add_argument("--holdout", default=",".join(str(v) for v in HOLDOUT))
    ap.add_argument("--test-views", type=int)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"gsplat_renders: {out} exists", file=sys.stderr)
        return 2
    try:
        holdout = [int(v) for v in args.holdout.split(",") if v]
    except ValueError:
        print("gsplat_renders: --holdout is a comma list of train view indices", file=sys.stderr)
        return 2
    try:
        size, meta, render = gsplat_renderer(Path(args.model), Path(args.scene_dir))
        summary = write_splits(Path(args.scene_dir), size, out, render, holdout, args.train_views, args.test_views)
        report = {"format": FORMAT, "model": Path(args.model).name, "scene": Path(args.scene_dir).name,
                  "model_meta": {k: meta.get(k) for k in ("size", "sh_degree", "step", "seed", "K")},
                  "holdout": holdout, **summary}
        (out / "renders.json").write_text(json.dumps(report, indent=1))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"gsplat_renders: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: {"views": v["views"], "psnr": round(v["psnr"], 3)} for k, v in summary.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
