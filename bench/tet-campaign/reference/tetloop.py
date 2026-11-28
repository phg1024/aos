"""The trusted training loop and its fixed recipe: one scene's train views, one tet mesh, one renderer.

    python3 -I tetloop.py --scene-dir DIR --mesh MESH.npz --out DIR [--renderer tetref|DIR]
        [--iterations N] [--lr-density X] [--lr-sh0 X] [--lr-sh1 X] [--color tet|corner|vertex]
        [--seed N] [--resume CHECKPOINT] [--device cuda]

The renderer is a module with prepare(vertices, tets, neighbors=..., device=...) -> mesh, called
once, and render(mesh, params, camera) -> [H, W, 3], differentiable in params = {"density": [T]} and
one color layout (spec.py): "sh" [T, 4, 3], "corner_sh" [T, 4, 4, 3] or "vertex_sh" [V, 4, 3], as the
recipe's color says; camera = {"w2c", "K", "width", "height"} as tetref/spec.py says. "tetref" is the
reference; a directory is a candidate's build (build.py's --out): the package tetcand from <dir>/src and
its extension modules from <dir>/work/ext, as <dir>/build.json lists them. The parent that starts this
loop checks the build first (build.verify); the loop only loads it. A candidate runs only the frozen layout, "tet" ("sh"): "corner" and "vertex" are the
reference's measured alternatives (sizing c1 and h3c), for reruns of the sizing only, and the loop
refuses them with a candidate. The loop owns everything else, so a candidate cannot change the recipe:
- views: one per iteration, in a random order per pass over the train views (torch.Generator seeded
  with the recipe's seed);
- loss: (1 - ssim_lambda) L1 + ssim_lambda (1 - SSIM), SSIM as 3DGS computes it (11 x 11 Gaussian
  window, sigma 1.5, "same" zero padding), against blender.py's ground truth on white;
- Adam (PyTorch's) on three tensors with their own rates: the raw densities, the SH DC terms and the
  linear SH terms of the recipe's color layout. Densities start at init_density (softplus), colors at
  init_color grey;
- checkpoints every checkpoint_every iterations (params, Adam, the view order and the generator),
  each written whole (to a temporary name, synced, then renamed), and at the end model.npz in the
  fixed format (save_model). --resume continues from a checkpoint whose iteration matches its name and
  whose recipe and mesh match, read as weights only (no pickled code) and checked before a candidate
  is imported;
- the params are the loop's: render() must not change them. Their version counters are read before
  each render and checked after it and after the backward pass, and the image must not share storage
  with them; either refuses the fit ("params modified in place by render").
--seed sets the recipe's seed for the reference only (the freeze's fits over seeds); a candidate runs
seed 0. The iteration count and the learning rates are recipe fields, set at the freeze by the sizing run;
freeze-size.json records the frozen size and the measurements behind it.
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
import re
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
    # Frozen 2026-11-13 (freeze-size.json): h3t, lego, 200k hull points, 26.31 dB test at 2500
    # iterations, 0.396 s an iteration.
    "iterations": 2500,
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
    # The color layout (spec.COLORS): one SH set per tet, per tet corner, or per mesh vertex.
    "color": "tet",
}
# What the sizing run may set before the freeze; everything else is fixed.
SETTABLE = ("iterations", "lr_density", "lr_sh0", "lr_sh1", "color")
MODEL_FORMAT = "aos-ch13-tet-1"
# PyTorch's allocator for every fit. The trusted parent (bench, gatefit, sizing) sets it in the child's
# environment; it is read when CUDA starts, after the candidate is imported, so the loop does not set
# it itself but records what it was given and what it found at the end. g1: 20k points, NVML 7106 MiB
# with the default allocator, 3446 with this, at the same step time.
ALLOC_CONF = "expandable_segments:True"


def color_shape(color: str, tets: int, vertices: int) -> tuple:
    """The SH array's shape of a color layout."""
    return {"tet": (tets, 4, 3), "corner": (tets, 4, 4, 3), "vertex": (vertices, 4, 3)}[color]


def save_model(path: Path, params: dict, meta: dict) -> None:
    """model.npz: a per-tet model, density (raw, float32 [T]) and one color layout's SH (float32; spec.COLOR_KEYS),
    or a vertex-density one (spec.DENSITY_LAYOUTS: the high-quality reference's), vertex_log_density (float32 [V])
    and vertex_sh (float32 [V, 4, 3]); and meta (JSON) with the format, the color and the density layout."""
    density = spec.density_layout(params)
    kind = spec.color_kind(params)
    if density == "vertex" and kind != "vertex":
        raise ValueError("a vertex-density model file holds vertex_sh (decision 25's single layout)")
    d = np.asarray(params[spec.DENSITY_KEYS[density]], np.float32)
    sh = np.asarray(params[spec.COLOR_KEYS[kind]], np.float32)
    # per-tet SH has the density's length; vertex SH has a vertex density's (a per-tet density's mesh is unknown here)
    same = kind != "vertex" or density == "vertex"
    if d.ndim != 1 or sh.shape[-2:] != (4, 3) or sh.ndim != (4 if kind == "corner" else 3) \
            or (same and sh.shape[0] != len(d)):
        raise ValueError(f"shapes {d.shape} and {sh.shape} for density {density}, color {kind}")
    with open(path, "wb") as f:
        np.savez(f, **{spec.DENSITY_KEYS[density]: d, spec.COLOR_KEYS[kind]: sh},
                 meta=np.array(json.dumps(dict(meta, format=MODEL_FORMAT, color=kind, density=density),
                                          sort_keys=True)))


def load_model(path: Path) -> tuple:
    """(params {the density layout's key, the color layout's key: numpy}, meta). The keys must be what the meta
    says: its color, and its density ("tet" when the meta has none, as Part 1's files do)."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format") != MODEL_FORMAT:
            raise ValueError(f"{path}: format {meta.get('format')!r}, want {MODEL_FORMAT}")
        params = {k: z[k] for k in z.files if k != "meta"}
    density, kind = spec.density_layout(params), spec.color_kind(params)
    if len(params) != 2 or density != meta.get("density", "tet") or kind != meta.get("color", kind):
        raise ValueError(f"{path}: arrays {sorted(params)} are not the meta's density {meta.get('density', 'tet')!r} "
                         f"and color {meta.get('color')!r}")
    return params, meta


def initial_params(tets: int, recipe: dict, vertices: int = 0) -> dict:
    """{"density" [T], "sh0" (the DC terms), "sh1" (the linear terms)} as numpy float32, in the recipe's
    color layout: sh0 is the layout's shape with 1 in place of 4, sh1 with 3."""
    shape = color_shape(recipe.get("color", "tet"), tets, vertices)
    lead = shape[:-2]
    return {"density": np.full(tets, spec.softplus_inverse(recipe["init_density"]), np.float32),
            "sh0": np.full(lead + (1, 3), (recipe["init_color"] - 0.5) / spec.SH_C0, np.float32),
            "sh1": np.zeros(lead + (3, 3), np.float32)}


def render_params(params: dict, color: str) -> dict:
    """The renderer's params from the trained tensors: the SH terms joined along their second-last axis."""
    import torch
    return {"density": params["density"], spec.COLOR_KEYS[color]: torch.cat([params["sh0"], params["sh1"]], -2)}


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
    if not (path / "src" / "tetcand" / "__init__.py").is_file():
        raise ValueError(f"{path} is not a build with a tetcand package")
    record = json.loads((path / "build.json").read_text())
    sys.path[:0] = [str(path / "src")] + [str(path / "work" / "ext" / e["name"]) for e in record["extensions"]]
    import tetcand
    return tetcand


CHECKPOINT = re.compile(r"^checkpoint-(\d{6})\.pt$")


class Tampered(RuntimeError):
    pass


def read_checkpoint(path: Path, recipe: dict, mesh_sha256: str) -> dict:
    """A checkpoint's state, read as weights only, after checking that its iteration is its name's and
    that its recipe and mesh are this fit's; ValueError otherwise."""
    import torch
    m = CHECKPOINT.match(Path(path).name)
    if not m:
        raise ValueError(f"{path} is not named as a checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("iteration") != int(m.group(1)):
        raise ValueError(f"{path} holds iteration {state.get('iteration')}, not its name's")
    if state.get("recipe") != recipe or state.get("mesh_sha256") != mesh_sha256:
        raise ValueError(f"{path} was written for another recipe or mesh")
    return state


def save_checkpoint(path: Path, state: dict) -> None:
    """Whole or not at all: a reader never sees a partly written checkpoint."""
    import torch
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def versions(params: dict) -> list:
    return [p._version for p in params.values()]


def storage_of(t) -> int:
    return t.untyped_storage().data_ptr()


def fit(renderer, scene_dir: Path, mesh_path: Path, out: Path, recipe: dict, device: str = "cuda",
        resume: Path | None = None, state: dict | None = None) -> dict:
    """Fits the scene and writes out/model.npz; returns the summary. With resume, state is its content
    (read_checkpoint), read before the renderer was imported."""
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
    color = recipe.get("color", "tet")
    params = {k: torch.tensor(v, device=device, requires_grad=True)
              for k, v in initial_params(len(mesh.tets), recipe, len(mesh.vertices)).items()}
    optimizer = torch.optim.Adam([{"params": [params["density"]], "lr": recipe["lr_density"]},
                                  {"params": [params["sh0"]], "lr": recipe["lr_sh0"]},
                                  {"params": [params["sh1"]], "lr": recipe["lr_sh1"]}], eps=recipe["adam_eps"])
    gen = torch.Generator().manual_seed(recipe["seed"])
    views, start, order = len(train.names), 0, None
    if resume is not None:
        # On the CPU: the generator's state must stay there; copy_ and Adam move the rest to the params.
        state = state if state is not None else read_checkpoint(resume, recipe, sha)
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
        before = versions(params)
        img = renderer.render(prepared, render_params(params, color), camera(train, i))
        if versions(params) != before or storage_of(img) in {storage_of(p) for p in params.values()}:
            raise Tampered(f"params modified in place by render at iteration {it}")
        gt = images[i]
        loss = (1.0 - lam) * (img - gt).abs().mean() + lam * (1.0 - ssim_torch(img, gt))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if versions(params) != before:
            raise Tampered(f"params modified in place by the backward pass at iteration {it}")
        optimizer.step()
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise RuntimeError(f"loss is {loss_value} at iteration {it}")
        done = it + 1
        if done % recipe["checkpoint_every"] == 0 and done < recipe["iterations"]:
            path = out / f"checkpoint-{done:06d}.pt"
            save_checkpoint(path, {"iteration": done, "params": {k: v.detach() for k, v in params.items()},
                                   "optimizer": optimizer.state_dict(), "generator": gen.get_state(), "order": order,
                                   "recipe": recipe, "mesh_sha256": sha})
            written.append(path.name)
    if cuda:
        torch.cuda.synchronize()
    loop_seconds = time.perf_counter() - t_loop
    save_model(out / "model.npz", {k: v.detach().cpu().numpy() for k, v in render_params(params, color).items()},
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

    arrays, meta = load_model(model_path)
    mesh = tetmesh.load(mesh_path)
    if meta["mesh_sha256"] != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    data = blender.load_split(scene_dir, split, meta["recipe"]["size"])
    prepared = renderer.prepare(torch.as_tensor(mesh.vertices, device=device),
                                torch.as_tensor(mesh.tets, dtype=torch.long, device=device),
                                neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long, device=device),
                                device=device)
    params = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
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
    ap.add_argument("--color", choices=spec.COLORS, default=RECIPE["color"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--resume")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    recipe = dict(RECIPE, iterations=args.iterations, lr_density=args.lr_density, lr_sh0=args.lr_sh0,
                  lr_sh1=args.lr_sh1, color=args.color)
    if args.seed is not None:
        if args.renderer != "tetref":
            print("tetloop: --seed is for the reference's freeze fits; a candidate runs the recipe's seed",
                  file=sys.stderr)
            return 2
        recipe["seed"] = args.seed
    if recipe["iterations"] < 1 or not all(0 < recipe[k] < 1 for k in ("lr_density", "lr_sh0", "lr_sh1")):
        print("tetloop: iterations must be positive and learning rates in (0, 1)", file=sys.stderr)
        return 2
    if args.renderer != "tetref" and recipe["color"] != RECIPE["color"]:
        print(f"tetloop: a candidate runs only the frozen color layout, {RECIPE['color']}", file=sys.stderr)
        return 2
    out = Path(args.out)
    if args.resume is None and (out / "model.npz").exists():
        print(f"tetloop: {out / 'model.npz'} exists", file=sys.stderr)
        return 2
    alloc_at_start = os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
    try:
        state = None
        if args.resume:  # before the candidate is imported
            state = read_checkpoint(Path(args.resume), recipe, tetmesh.load(Path(args.mesh)).meta["sha256"])
        renderer = load_renderer(args.renderer)
        summary = fit(renderer, Path(args.scene_dir), Path(args.mesh), out, recipe, args.device,
                      Path(args.resume) if args.resume else None, state)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"tetloop: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    summary.update(alloc_conf_at_start=alloc_at_start, alloc_conf_at_end=os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
