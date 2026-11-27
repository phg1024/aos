"""One snapshot of a study fit, scored with tetref in a child of its own (study.py watches its card memory).

    python3 -I score.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --renders OUT.npz
        [--test-views N] [--train-views N] [--timing-views N] [--figures DIR --figure-views r_0,r_50]
        [--device cuda] [--split-renders DIR]

- test: PSNR and SSIM per view (quality.py, float64, the render clamped to [0, 1]: tetloop.evaluate's way)
  over the first N test views (all 200 by default); the renders go to OUT.npz as uint8 with their view names,
  for lpips_score.py;
- train: the same over the first N train views (default 25) that the fit trained on, for the train-test gap;
- with --holdout (train view indices the fit held out): the same over those views, "heldout";
- with --split-renders DIR: the train and held-out renders kept too, as DIR/train.npz and DIR/heldout.npz in the
  test renders' format (errsplit.py --split train reads them; MEMO-edges.md's free check);
- with --timing-views N: tetref's time per frame at the data's size over the first N test poses, under
  no_grad, each synchronized, after TIMING_WARMUP frames; PyTorch's peaks over those frames alone;
- with --figures: visuals.comparison (truth | render | error) of each named test view, as <view>.png.
Prints one JSON line. Exit status: 0 scored, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))
sys.path.append(str(HERE))  # vdensity (python -I leaves the script's directory off sys.path)

import blender  # noqa: E402
import quality  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402
import visuals  # noqa: E402

TIMING_WARMUP = 3


def score(scene_dir: Path, mesh_path: Path, model_path: Path, renders: Path, test_views: int | None = None,
          train_views: int = 25, timing_views: int = 0, figures: Path | None = None, figure_views=(),
          device: str = "cuda", holdout=(), split_renders: Path | None = None) -> dict:
    import torch
    import tetref
    import vdensity  # a per-tet model renders through tetref.render itself; a per-vertex one through vdensity

    arrays, meta = tetloop.load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    size = meta["recipe"]["size"]
    cuda = str(device).startswith("cuda")
    prepared = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                              torch.as_tensor(mesh.tets, dtype=torch.long, device=device), device=device)
    params = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
    term = vdensity.colour_term(meta)  # per-vertex colour's B, as the model was fitted
    out = {"model": model_path.name, "tets": int(len(mesh.tets)), "vertices": int(len(mesh.vertices)),
           "color": meta.get("color"), "iteration": meta.get("iterations"), "colour_term": term}

    def run(split: str, n: int | None, keep, only=None) -> dict:
        """keep: None, or the path the renders go to."""
        data = blender.load_split(scene_dir, split, size)
        index = list(range(len(data.names))) if only is None else [i for i in only if i < len(data.names)]
        count = len(index) if n is None else min(n, len(index))
        psnrs, ssims, imgs = [], [], []
        with torch.no_grad():
            for i in index[:count]:
                img = vdensity.render(prepared, params, tetloop.camera(data, i),
                                      colour_term=term).clamp(0.0, 1.0).double().cpu().numpy()
                gt = data.images[i].astype(np.float64) / 255.0
                psnrs.append(quality.psnr(img, gt))
                ssims.append(quality.ssim(img, gt))
                if keep:
                    imgs.append(visuals.to_uint8(img))
                    view = Path(data.names[i]).stem
                    if split == "test" and view in figure_views and figures is not None:
                        figures.mkdir(parents=True, exist_ok=True)
                        visuals.write_png(figures / f"{view}.png", visuals.comparison(data.images[i], img))
        if keep:
            with open(keep, "wb") as f:
                np.savez(f, names=np.array([data.names[i] for i in index[:count]]), images=np.stack(imgs))
        return {"views": count, "names": [Path(data.names[i]).stem for i in index[:count]], "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)), "psnr_per_view": psnrs,
                "ssim_per_view": ssims}

    t0 = time.perf_counter()
    out["test"] = run("test", test_views, renders)
    held = sorted(set(holdout))
    if split_renders is not None:
        Path(split_renders).mkdir(parents=True, exist_ok=True)
    kept = (lambda name: None) if split_renders is None else (lambda name: Path(split_renders) / f"{name}.npz")
    if held:
        n_train = len(blender.load_split(scene_dir, "train", size, with_images=False).names)
        out["train"] = run("train", train_views, kept("train"), [i for i in range(n_train) if i not in set(held)])
        out["heldout"] = run("train", None, kept("heldout"), held)
    else:
        out["train"] = run("train", train_views, kept("train"))
    out["score_seconds"] = time.perf_counter() - t0
    if timing_views:
        data = blender.load_split(scene_dir, "test", size, with_images=False)
        n = min(timing_views, len(data.names))
        with torch.no_grad():
            for i in range(TIMING_WARMUP):
                vdensity.render(prepared, params, tetloop.camera(data, i % n), colour_term=term)
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            times = []
            for i in range(n):
                t = time.perf_counter()
                vdensity.render(prepared, params, tetloop.camera(data, i), colour_term=term)
                if cuda:
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
        out["timing"] = {"views": n, "size": size, "ms_per_frame": 1000 * float(np.mean(times)),
                         "ms_median": 1000 * float(np.median(times)), "ms_per_view": [1000 * t for t in times],
                         "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
                         "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20 if cuda else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--renders", required=True)
    ap.add_argument("--test-views", type=int)
    ap.add_argument("--train-views", type=int, default=25)
    ap.add_argument("--timing-views", type=int, default=0)
    ap.add_argument("--figures")
    ap.add_argument("--figure-views", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--holdout", default="", help="comma list of train view indices the fit held out")
    ap.add_argument("--split-renders", help="a directory: keep the train and held-out renders there too")
    args = ap.parse_args(argv)
    try:
        result = score(Path(args.scene_dir), Path(args.mesh), Path(args.model), Path(args.renders), args.test_views,
                       args.train_views, args.timing_views, Path(args.figures) if args.figures else None,
                       tuple(v for v in args.figure_views.split(",") if v), args.device,
                       [int(v) for v in args.holdout.split(",") if v],
                       Path(args.split_renders) if args.split_renders else None)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"score: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
