"""LPIPS-VGG of a study snapshot's test renders, in the gsplat env, as the Phase 0 baseline computes it.

    <gsplat env>/bin/python -I lpips_score.py --scene-dir DIR --renders R.npz [--renders ...] --out OUT.json
        [--device cuda]

phase0/gsplat/train_blender.py's evaluate(): lpips.LPIPS(net="vgg") on [1, 3, H, W] images in [0, 1], twice:
lpips_vgg with normalize=True (mapped to [-1, 1], as the LPIPS authors intend; the primary) and lpips_vgg_3dgs
with normalize=False (3DGS's convention; the secondary), against the test photos composited on white at the
renders' size (blender.py). The renders are score.py's uint8 (gsplat's were float): the rounding is at most half
a level. TORCH_HOME must hold the VGG weights already (train_blender.lpips_weights_present); nothing is fetched.
Writes OUT.json ({renders file: {"views", "lpips_vgg", "lpips_vgg_3dgs", per view}}). Exit 0, 1 failed, 2 usage.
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


def lpips_of(scene_dir: Path, renders: Path, net, device) -> dict:
    import torch
    with np.load(renders, allow_pickle=False) as z:
        names, images = [str(n) for n in z["names"]], z["images"]
    data = blender.load_split(scene_dir, "test", images.shape[1])
    index = {n: i for i, n in enumerate(data.names)}
    a, b = [], []
    with torch.no_grad():
        for name, img in zip(names, images):
            x = torch.as_tensor(img, device=device).float().permute(2, 0, 1)[None] / 255.0
            y = torch.as_tensor(data.images[index[name]], device=device).float().permute(2, 0, 1)[None] / 255.0
            a.append(net(x, y, normalize=True).item())
            b.append(net(x, y, normalize=False).item())
    return {"views": len(a), "lpips_vgg": float(np.mean(a)), "lpips_vgg_3dgs": float(np.mean(b)),
            "lpips_vgg_per_view": a, "lpips_vgg_3dgs_per_view": b}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--renders", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    try:
        import lpips
        import train_blender
        train_blender.lpips_weights_present()
        net = lpips.LPIPS(net="vgg", verbose=False).to(args.device).eval()
        result = {Path(r).name: lpips_of(Path(args.scene_dir), Path(r), net, args.device) for r in args.renders}
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"lpips_score: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(result))
    print(json.dumps({k: {"lpips_vgg": v["lpips_vgg"], "lpips_vgg_3dgs": v["lpips_vgg_3dgs"]} for k, v in result.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
