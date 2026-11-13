"""The trusted training loop and its fixed recipe: one scene's train views, one tet mesh, one renderer.

    python3 -I tetloop.py --scene-dir DIR --mesh MESH.npz --out DIR [--renderer tetref|DIR]
        [--iterations N] [--lr-density X] [--lr-sh0 X] [--lr-sh1 X] [--resume CHECKPOINT] [--device cuda]

The renderer is a module with prepare(vertices, tets, neighbors=..., device=...) -> mesh, called
once, and render(mesh, params, camera) -> [H, W, 3], differentiable in params = {"density": [T],
"sh": [T, 4, 3]}; camera = {"w2c", "K", "width", "height"} as tetref/spec.py says. "tetref" is the
reference; a directory is a candidate, imported as the package tetcand inside it (provisional: build.py
fixes the layout). The loop owns everything else, so a candidate cannot change the recipe:
- views: one per iteration, in a random order per pass over the train views (torch.Generator seeded
  with the recipe's seed);
- loss: (1 - ssim_lambda) L1 + ssim_lambda (1 - SSIM), SSIM as 3DGS computes it (11 x 11 Gaussian
  window, sigma 1.5, "same" zero padding), against blender.py's ground truth on white;
- Adam (PyTorch's) on three tensors with their own rates: the raw densities, the SH DC term and the
  three linear SH terms. Densities start at init_density (softplus), colors at init_color grey;
- checkpoints every checkpoint_every iterations (params, Adam, the view order and the generator),
  and at the end model.npz in the fixed format (save_model). --resume continues from a checkpoint
  whose recipe and mesh match.
The iteration count and the learning rates are recipe fields, set at the freeze by the sizing run.
It prints one JSON line: iterations, the last loss, the files written, the setup and loop seconds,
on the card PyTorch's peaks, and PYTORCH_CUDA_ALLOC_CONF as given at the start and as found at the
end (the parent sets it to ALLOC_CONF and refuses a run where either differs). The parent times the
whole process.
Exit status: 0 fitted, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender  # noqa: E402
import quality  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402

RECIPE = {
    "iterations": 3000,
    "size": blender.SIZE,
    "lr_density": 0.05,
    "lr_sh0": 0.01,
    "lr_sh1": 0.005,
    "adam_eps": 1e-15,
    "init_density": 0.05,
    "init_color": 0.5,
    "ssim_lambda": 0.2,
    "background": spec.BACKGROUND,
    "seed": 0,
    "checkpoint_every": 500,
}
# What the sizing run may set before the freeze; everything else is fixed.
SETTABLE = ("iterations", "lr_density", "lr_sh0", "lr_sh1")
MODEL_FORMAT = "aos-ch13-tet-1"
# PyTorch's allocator for every fit. The trusted parent (bench, gatefit, sizing) sets it in the child's
# environment; it is read when CUDA starts, after the candidate is imported, so the loop does not set
# it itself but records what it was given and what it found at the end. g1: 20k points, NVML 7106 MiB
# with the default allocator, 3446 with this, at the same step time.
ALLOC_CONF = "expandable_segments:True"


def save_model(path: Path, density: np.ndarray, sh: np.ndarray, meta: dict) -> None:
    """model.npz: density (raw, float32 [T]), sh (float32 [T, 4, 3]) and meta (JSON)."""
    density = np.asarray(density, np.float32)
    sh = np.asarray(sh, np.float32)
    if density.ndim != 1 or sh.shape != (len(density), 4, 3):
        raise ValueError(f"shapes {density.shape} and {sh.shape}")
    with open(path, "wb") as f:
        np.savez(f, density=density, sh=sh, meta=np.array(json.dumps(dict(meta, format=MODEL_FORMAT), sort_keys=True)))


def load_model(path: Path) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format") != MODEL_FORMAT:
            raise ValueError(f"{path}: format {meta.get('format')!r}, want {MODEL_FORMAT}")
        return z["density"], z["sh"], meta


def initial_params(tets: int, recipe: dict) -> tuple:
    """(raw densities [T], SH DC [T, 1, 3], SH linear [T, 3, 3]) as numpy float32."""
    density = np.full(tets, spec.softplus_inverse(recipe["init_density"]), np.float32)
    sh0 = np.full((tets, 1, 3), (recipe["init_color"] - 0.5) / spec.SH_C0, np.float32)
    return density, sh0, np.zeros((tets, 3, 3), np.float32)


def camera(split, i: int) -> dict:
    return {"w2c": split.w2c[i], "K": split.K, "width": split.width, "height": split.height}


def ssim_torch(img, gt):
    """3DGS's SSIM of [H, W, 3] tensors: 11 x 11 Gaussian window, zero ("same") padding, the mean."""
    import torch
    import torch.nn.functional as F

    g = torch.as_tensor(quality.gaussian_window(), dtype=img.dtype, device=img.device)
    window = (g[:, None] * g[None, :]).expand(3, 1, -1, -1).contiguous()
    x, y = img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]

    def blur(t):
        return F.conv2d(t, window, padding=quality.WINDOW // 2, groups=3)

    mu_x, mu_y = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mu_x ** 2, blur(y * y) - mu_y ** 2, blur(x * y) - mu_x * mu_y
    c1, c2 = quality.C1, quality.C2
    return (((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))).mean()


def load_renderer(name: str):
    if name == "tetref":
        import tetref
        return tetref
    path = Path(name).resolve()
    if not (path / "tetcand" / "__init__.py").is_file():
        raise ValueError(f"{path} has no tetcand package")
    sys.path.insert(0, str(path))
    import tetcand
    return tetcand


def fit(renderer, scene_dir: Path, mesh_path: Path, out: Path, recipe: dict, device: str = "cuda",
        resume: Path | None = None) -> dict:
    """Fits the scene and writes out/model.npz; returns the summary."""
    import torch

    t_start = time.perf_counter()
    mesh = tetmesh.load(mesh_path)
    sha = mesh.meta["sha256"]
    train = blender.load_split(scene_dir, "train", recipe["size"])
    images = torch.as_tensor(train.images, device=device).float() / 255.0
    prepared = renderer.prepare(torch.as_tensor(mesh.vertices, device=device),
                                torch.as_tensor(mesh.tets, dtype=torch.long, device=device),
                                neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long, device=device),
                                device=device)
    d0, s0, s1 = initial_params(len(mesh.tets), recipe)
    params = {k: torch.tensor(v, device=device, requires_grad=True)
              for k, v in (("density", d0), ("sh0", s0), ("sh1", s1))}
    optimizer = torch.optim.Adam([{"params": [params["density"]], "lr": recipe["lr_density"]},
                                  {"params": [params["sh0"]], "lr": recipe["lr_sh0"]},
                                  {"params": [params["sh1"]], "lr": recipe["lr_sh1"]}], eps=recipe["adam_eps"])
    gen = torch.Generator().manual_seed(recipe["seed"])
    views, start, order = len(train.names), 0, None
    if resume is not None:
        # On the CPU: the generator's state must stay there; copy_ and Adam move the rest to the params.
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["recipe"] != recipe or state["mesh_sha256"] != sha:
            raise ValueError(f"{resume} was written for another recipe or mesh")
        with torch.no_grad():
            for k in params:
                params[k].copy_(state["params"][k])
        optimizer.load_state_dict(state["optimizer"])
        gen.set_state(state["generator"])
        start, order = state["iteration"], state["order"]
    out.mkdir(parents=True, exist_ok=True)
    written, loss_value = [], math.nan
    lam = recipe["ssim_lambda"]
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.cuda.synchronize()
    t_loop = time.perf_counter()
    for it in range(start, recipe["iterations"]):
        if it % views == 0:
            order = torch.randperm(views, generator=gen).tolist()
        i = order[it % views]
        img = renderer.render(prepared, {"density": params["density"],
                                         "sh": torch.cat([params["sh0"], params["sh1"]], 1)}, camera(train, i))
        gt = images[i]
        loss = (1.0 - lam) * (img - gt).abs().mean() + lam * (1.0 - ssim_torch(img, gt))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"loss is {loss_value} at iteration {it}")
        done = it + 1
        if done % recipe["checkpoint_every"] == 0 and done < recipe["iterations"]:
            path = out / f"checkpoint-{done:06d}.pt"
            torch.save({"iteration": done, "params": {k: v.detach() for k, v in params.items()},
                        "optimizer": optimizer.state_dict(), "generator": gen.get_state(), "order": order,
                        "recipe": recipe, "mesh_sha256": sha}, path)
            written.append(path.name)
    if cuda:
        torch.cuda.synchronize()
    loop_seconds = time.perf_counter() - t_loop
    sh = torch.cat([params["sh0"], params["sh1"]], 1).detach().cpu().numpy()
    save_model(out / "model.npz", params["density"].detach().cpu().numpy(), sh,
               {"recipe": recipe, "iterations": recipe["iterations"], "mesh_sha256": sha,
                "scene": Path(scene_dir).name, "renderer": getattr(renderer, "__name__", "")})
    written.append("model.npz")
    return {"iterations": recipe["iterations"], "resumed_from": start, "last_loss": loss_value, "written": written,
            "tets": int(len(mesh.tets)), "setup_seconds": t_loop - t_start, "loop_seconds": loop_seconds,
            "seconds_per_iteration": loop_seconds / max(1, recipe["iterations"] - start),
            "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
            "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20 if cuda else None}


def evaluate(renderer, scene_dir: Path, mesh_path: Path, model_path: Path, split: str = "test",
             device: str = "cuda", views: int | None = None) -> dict:
    """PSNR and SSIM of a model on a split's views (quality.py, float64), with renderer; with views,
    the first that many only."""
    import torch

    density, sh, meta = load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    data = blender.load_split(scene_dir, split, meta["recipe"]["size"])
    prepared = renderer.prepare(torch.as_tensor(mesh.vertices, device=device),
                                torch.as_tensor(mesh.tets, dtype=torch.long, device=device),
                                neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long, device=device),
                                device=device)
    params = {"density": torch.as_tensor(density, device=device), "sh": torch.as_tensor(sh, device=device)}
    psnrs, ssims = [], []
    with torch.no_grad():
        for i in range(min(len(data.names), views or len(data.names))):
            img = renderer.render(prepared, params, camera(data, i)).clamp(0.0, 1.0).double().cpu().numpy()
            gt = data.images[i].astype(np.float64) / 255.0
            psnrs.append(quality.psnr(img, gt))
            ssims.append(quality.ssim(img, gt))
    return {"split": split, "views": len(psnrs), "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)),
            "psnr_per_view": psnrs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--renderer", default="tetref")
    ap.add_argument("--iterations", type=int, default=RECIPE["iterations"])
    ap.add_argument("--lr-density", type=float, default=RECIPE["lr_density"])
    ap.add_argument("--lr-sh0", type=float, default=RECIPE["lr_sh0"])
    ap.add_argument("--lr-sh1", type=float, default=RECIPE["lr_sh1"])
    ap.add_argument("--resume")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    recipe = dict(RECIPE, iterations=args.iterations, lr_density=args.lr_density, lr_sh0=args.lr_sh0,
                  lr_sh1=args.lr_sh1)
    if recipe["iterations"] < 1 or not all(0 < recipe[k] < 1 for k in ("lr_density", "lr_sh0", "lr_sh1")):
        print("tetloop: iterations must be positive and learning rates in (0, 1)", file=sys.stderr)
        return 2
    out = Path(args.out)
    if args.resume is None and (out / "model.npz").exists():
        print(f"tetloop: {out / 'model.npz'} exists", file=sys.stderr)
        return 2
    alloc_at_start = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    try:
        renderer = load_renderer(args.renderer)
        summary = fit(renderer, Path(args.scene_dir), Path(args.mesh), out, recipe, args.device,
                      Path(args.resume) if args.resume else None)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"tetloop: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    summary.update(alloc_conf_at_start=alloc_at_start, alloc_conf_at_end=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
