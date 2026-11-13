"""Renders a model saved by train_blender.py --visuals, without training again.

    <gsplat env>/bin/python -I render_gaussians.py MODEL.npz --scene-dir DIR --out DIR
        [--split test] [--views r_0 r_50 r_100 r_150]

For each view, the same comparison PNG as the trainer's (ground truth | render
| error) and a views.json with each view's PSNR, through the trainer's own
rasterize() and raster_options() at the model's recorded size, SH degree and
recipe. The scene's cameras and images come from --scene-dir; the intrinsics
must match the model's. OUT must not exist. shN is stored as float16, so a
render is close to the trainer's, not bit-equal (reference/visuals.py).
Exit status: 0 rendered, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference"))
# Under python -I the script's own directory is not on sys.path: train_blender is beside it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import blender  # noqa: E402
import quality  # noqa: E402
import train_blender  # noqa: E402
import visuals  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model")
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--views", nargs="+", default=list(visuals.VIEWS))
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"render_gaussians: {out} exists", file=sys.stderr)
        return 2
    try:
        params, meta = visuals.load_model(Path(args.model))
        split = blender.load_split(Path(args.scene_dir), args.split, meta["size"])
        if not np.allclose(split.K, np.asarray(meta["K"]), rtol=0, atol=1e-9):
            raise ValueError(f"the scene's intrinsics {split.K.tolist()} are not the model's {meta['K']}")
        ids = [visuals.view_index(split.names, v) for v in args.views]

        import torch
        from gsplat import csrc  # noqa: F401 - the extension built at install; never the JIT fallback
        from gsplat import rasterization

        dev = torch.device("cuda")
        f32 = dict(dtype=torch.float32, device=dev)
        recipe = meta["recipe"]
        tensors = {k: torch.as_tensor(v, **f32) for k, v in params.items()}
        options = train_blender.raster_options(recipe, cameras=1)
        options["backgrounds"] = torch.as_tensor(options["backgrounds"], **f32)
        K = torch.as_tensor(split.K, **f32)[None]
        w2c = torch.as_tensor(split.w2c, **f32)
        views = {}
        with torch.no_grad():
            for name, i in zip(args.views, ids):
                img = train_blender.rasterize(rasterization, tensors, w2c[i:i + 1], K, meta["size"], meta["sh_degree"],
                                              recipe, options)[0].clamp(0.0, 1.0)[0].double().cpu().numpy()
                gt = split.images[i]
                gt_f = (gt.astype(np.float32) / np.float32(255.0)).astype(np.float64)
                views[name] = (gt, img, quality.psnr(img, gt_f), None)
        visuals.write_views(out, views, dict(meta, rendered_from=str(args.model), split=args.split))
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"render_gaussians: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"render_gaussians: {len(views)} views in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
