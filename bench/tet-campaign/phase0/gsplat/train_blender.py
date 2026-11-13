"""Phase 0: fits one NeRF synthetic scene with gsplat and scores it on the test views.

    <gsplat env>/bin/python -I train_blender.py --scene-dir DIR --seed N --out OUT.json
        [--max-steps 30000] [--eval-steps 7000 30000] [--size 400|800] [--visuals]
        [--opacity-reset 3dgs|none] [--opacities-lr 0.05] [--ssim-padding valid|same]
        [--init-colors uniform|3dgs] [--init-quats random|identity]

gsplat's example trainer reads COLMAP scenes only, so this is a small trainer
against gsplat's rasterization API that follows the example's default recipe
(gsplat 1.5, examples/simple_trainer.py): Adam with its learning rates, the
means' rate times the scene scale and decayed to 1 percent, SH degree 3
raised one degree per 1,000 steps, loss 0.8 L1 + 0.2 (1 - SSIM), and
gsplat's DefaultStrategy for densification, with 3DGS's opacity resets restored
(gsplat 1.5.3 never makes them; strategy_class, --opacity-reset). Two choices the example cannot
make for Blender scenes: 100,000 random initial points in the cube
[-1.3, 1.3]^3, as 3DGS does for these scenes, and a white background.
As in the example, one 30,000-step run is scored at 7,000 and 30,000 steps:
the 7,000-step numbers are a checkpoint of that run, whose learning rate is
still decaying, not a run that ends at 7,000.

At each evaluation step it records test PSNR and SSIM (reference/quality.py,
as 3DGS computes them); LPIPS-VGG twice: lpips_vgg, the primary, with images
mapped to [-1, 1] as the LPIPS authors intend, and lpips_vgg_3dgs, a secondary
for comparison with published 3DGS tables only, with images passed as [0, 1]
as 3DGS reports it (gsplat's example reports LPIPS-alex by default, and this
convention only with --lpips_net vgg); the training time so far (the loop
only, not setup or evaluation), the render time per frame over the test
views, the Gaussian count, peak VRAM for training and for evaluation
apart, and where the fitted Gaussians sit (means_extent: per axis, the 0.1
and 99.9 percentiles and the min and max of the means of Gaussians with
opacity above 0.05), the evidence for the tet mesh's +-1.5 cube. The report is written after each evaluation, so a fit killed after
7,000 steps keeps its 7,000-step numbers; "complete" says whether it finished.
The LPIPS backbone must already be in TORCH_HOME: nothing is downloaded here.
With --visuals (off by default), each evaluation also writes the model and
pictures to OUT's stem + "-visuals" (reference/visuals.py says what): after the
evaluation's numbers are taken and outside the training time, and the report
gains a "visuals" entry. Without it, nothing of this runs.
Exit status: 0 fitted and scored, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import resource
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

PROCESS_START = time.perf_counter()

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reference"))

import numpy as np  # noqa: E402

import blender  # noqa: E402
import quality  # noqa: E402
import visuals as visual_files  # noqa: E402

# gsplat 1.5's simple_trainer defaults, for one image per step.
RECIPE = {
    "max_steps": 30_000,
    "eval_steps": [7_000, 30_000],
    "init_num_pts": 100_000,
    "init_extent": 1.3,
    "init_opa": 0.1,
    "init_scale": 1.0,
    "scene_scale_factor": 1.1,
    "sh_degree": 3,
    "sh_degree_interval": 1_000,
    "ssim_lambda": 0.2,
    "near_plane": 0.01,
    "far_plane": 1e10,
    "means_lr": 1.6e-4,
    "means_lr_final_ratio": 0.01,
    "scales_lr": 5e-3,
    "quats_lr": 1e-3,
    "opacities_lr": 5e-2,
    "sh0_lr": 2.5e-3,
    "shN_lr": 2.5e-3 / 20,
    "adam_eps": 1e-15,
    "packed": False,
    "rasterize_mode": "classic",
    "loss_ssim_padding": "same",
    "background": [1.0, 1.0, 1.0],
    "strategy": "DefaultStrategy (gsplat defaults)",
    # "3dgs": opacities reset as 3DGS does (see strategy_class); "none": gsplat 1.5.3 as released, which
    # never resets them. p0 ran before this field existed: a report without it means "none".
    "opacity_reset": "3dgs",
    # Where gsplat's example differs from 3DGS, selectable to measure one at a time (CHOICES). The defaults
    # are 3DGS's since a4 (2026-11-12), which met the 800 px bar with all three: loss SSIM with "same"
    # (zero) padding, every initial color 127/255 (its random SH DC, written to points3d.ply as uint8 and
    # read back), and identity rotations. Of the three only the colors were measured to matter (a5).
    # gsplat's example: "valid", "uniform", "random". opacities_lr 0.05 is 3DGS's for the paper too.
    "init_colors": "3dgs",
    "init_quats": "identity",
}
OPACITY_RESETS = ("3dgs", "none")
# The recipe fields a run may set (job.sh passes them through), with the values allowed.
CHOICES = {"opacity_reset": OPACITY_RESETS, "loss_ssim_padding": ("valid", "same"),
           "init_colors": ("uniform", "3dgs"), "init_quats": ("random", "identity")}
SIZES = (400, 800)
SH_C0 = 0.28209479177387814
VGG16_FILE = "vgg16-397923af.pth"
RENDER_WARMUP = 10
EXTENT_MIN_OPACITY = 0.05


def opacity_reset_due(step: int, reset_every: int, refine_stop_iter: int) -> bool:
    """3DGS's schedule (gsplat after #776): every reset_every steps while refining, never at step 0."""
    return 0 < step < refine_stop_iter and step % reset_every == 0


def strategy_class(default_strategy, reset_opa, opacity_reset: str):
    """The densification strategy for the recipe's opacity_reset, given gsplat's DefaultStrategy and
    gsplat.strategy.ops.reset_opa.

    gsplat 1.5.3 never resets opacities. Its DefaultStrategy.step_post_backward (gsplat/strategy/
    default.py:195 at the v1.5.3 tag) reads `if step % self.reset_every == 0 & step > 0:`. `&` binds
    tighter than the comparisons, so this is the chained comparison step % reset_every == (0 & step) > 0,
    and (0 & step) > 0 is never true. #735 (2025-06-24, in 1.5.3) added "& step > 0" so that step 0
    would not reset; #776 (2025-08-22, in no release) made it `and`. "none" keeps 1.5.3 as released.
    "3dgs" adds, after the unchanged step_post_backward, the reset that #776's code makes: on
    opacity_reset_due steps, reset_opa to prune_opa * 2 (0.01 by default), the same call and value,
    after that step's growing and pruning, as 3DGS does at 3000, 6000, 9000 and 12000."""
    if opacity_reset == "none":
        return default_strategy
    if opacity_reset != "3dgs":
        raise ValueError(f"opacity_reset must be one of {OPACITY_RESETS}, not {opacity_reset!r}")

    class Reset3DGS(default_strategy):
        def step_post_backward(self, params, optimizers, state, step, info, packed=False):
            super().step_post_backward(params, optimizers, state, step, info, packed=packed)
            if opacity_reset_due(step, self.reset_every, self.refine_stop_iter):
                reset_opa(params=params, optimizers=optimizers, state=state, value=self.prune_opa * 2.0)

    return Reset3DGS


def sh_degree_at(step: int, recipe: dict = RECIPE) -> int:
    return min(step // recipe["sh_degree_interval"], recipe["sh_degree"])


def means_lr_gamma(max_steps: int, recipe: dict = RECIPE) -> float:
    """Per-step decay that takes the means' learning rate to its final ratio at max_steps."""
    return recipe["means_lr_final_ratio"] ** (1.0 / max_steps)


def trace_text(limit: int = 16_000) -> str:
    """The current exception's traceback; when long, its start and its end, never only one."""
    text = traceback.format_exc()
    return text if len(text) <= limit else text[:limit // 2] + "\n[...]\n" + text[-limit // 2:]


def raster_options(recipe: dict = RECIPE, cameras: int = 1) -> dict:
    """The rasterization() arguments the recipe fixes, for `cameras` views and no batch dims; the
    background as a numpy array, [cameras, 3]. gsplat 1.5.3 wants backgrounds of shape image_dims +
    (channels,), with image_dims = means2d.shape[:-2]: (C,) unpacked, but () packed, so the background's
    shape depends on packed. toolchain_check.py rasterizes with these same options."""
    background = np.asarray(recipe["background"], np.float32)
    if not recipe["packed"]:
        background = np.repeat(background[None], cameras, axis=0)
    return {"packed": recipe["packed"], "rasterize_mode": recipe["rasterize_mode"], "backgrounds": background}


def rasterize(rasterization, params, w2c, K, size: int, sh_degree: int, recipe: dict, options: dict):
    """gsplat's rasterization() of params (as the optimizer holds them) for the views w2c [C, 4, 4].
    The trainer and render_gaussians.py both render through this."""
    import torch

    colors = torch.cat([params["sh0"], params["shN"]], 1)
    return rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors, viewmats=w2c, Ks=K,
        width=size, height=size, near_plane=recipe["near_plane"], far_plane=recipe["far_plane"],
        sh_degree=sh_degree, **options)


def initial_points(seed: int, recipe: dict = RECIPE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points uniform in the cube, random colors, and log scales from the 3 nearest neighbors."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    n, extent = recipe["init_num_pts"], recipe["init_extent"]
    points = rng.uniform(-extent, extent, size=(n, 3))
    rgb = rng.uniform(0.0, 1.0, size=(n, 3))
    if recipe.get("init_colors", "uniform") == "3dgs":
        # 3DGS: SH DC uniform in [0, 1/255], to RGB (x C0 + 0.5), to points3d.ply as uint8 (truncated),
        # read back over 255. Every point lands on 127/255. The draw above is kept so that the points
        # are the same in both modes.
        rgb = np.floor((rgb / 255.0 * SH_C0 + 0.5) * 255.0) / 255.0
    dists, _ = cKDTree(points).query(points, k=4)
    dist_avg = np.sqrt((dists[:, 1:] ** 2).mean(axis=1))
    log_scales = np.log(np.maximum(dist_avg, 1e-7) * recipe["init_scale"])
    return points, rgb, np.repeat(log_scales[:, None], 3, axis=1)


def identity_quats(n: int) -> np.ndarray:
    """3DGS's initial rotations: (w, x, y, z) = (1, 0, 0, 0), gsplat's quaternion order."""
    return np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))


def means_extent(means: np.ndarray, opacities: np.ndarray, min_opacity: float = EXTENT_MIN_OPACITY) -> dict:
    """Where Gaussians with opacity above min_opacity sit: per axis, the 0.1 and 99.9
    percentiles, the min and the max of their means, and the largest |coordinate| of each."""
    kept = np.asarray(means, np.float64)[np.asarray(opacities) > min_opacity]
    out = {"min_opacity": min_opacity, "count": int(len(kept))}
    if not len(kept):
        return out
    for axis, name in enumerate("xyz"):
        v = kept[:, axis]
        out[name] = {"p0.1": float(np.percentile(v, 0.1)), "p99.9": float(np.percentile(v, 99.9)),
                     "min": float(v.min()), "max": float(v.max())}
    out["max_abs_p"] = max(max(abs(out[a]["p0.1"]), abs(out[a]["p99.9"])) for a in "xyz")
    out["max_abs"] = max(max(abs(out[a]["min"]), abs(out[a]["max"])) for a in "xyz")
    return out


def ssim_torch(img, gt, padding: str):
    """3DGS's SSIM on [B, H, W, 3] tensors; padding "same" (zero) or "valid"."""
    import torch
    import torch.nn.functional as F

    g = torch.as_tensor(quality.gaussian_window(), dtype=img.dtype, device=img.device)
    window = (g[:, None] * g[None, :]).expand(3, 1, -1, -1).contiguous()
    pad = quality.WINDOW // 2 if padding == "same" else 0
    x, y = img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)

    def blur(t):
        return F.conv2d(t, window, padding=pad, groups=3)

    mu_x, mu_y = blur(x), blur(y)
    sxx = blur(x * x) - mu_x ** 2
    syy = blur(y * y) - mu_y ** 2
    sxy = blur(x * y) - mu_x * mu_y
    c1, c2 = quality.C1, quality.C2
    m = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return m.mean()


def check_ssim_matches() -> dict:
    """The loss's SSIM against quality.py's, with both paddings; returns the differences."""
    import torch

    rng = np.random.default_rng(0)
    a, b = rng.uniform(size=(48, 40, 3)), rng.uniform(size=(48, 40, 3))
    ta, tb = torch.as_tensor(a)[None], torch.as_tensor(b)[None]
    diffs = {"same": abs(ssim_torch(ta, tb, "same").item() - quality.ssim(a, b)),
             "valid": abs(ssim_torch(ta, tb, "valid").item() - quality.ssim_valid(a, b))}
    for padding, diff in diffs.items():
        if not diff <= 1e-9:
            raise RuntimeError(f"the torch SSIM with {padding} padding differs from quality.py by {diff}")
    return diffs


class VramPoller:
    """Peak GPU memory of this process as nvidia-smi reports it, polled once a second."""

    def __init__(self):
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        pid = str(os.getpid())
        while not self._stop.wait(1.0):
            try:
                out = subprocess.run(["nvidia-smi", *card_id(), "--query-compute-apps=pid,used_memory",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            for line in out.splitlines():
                fields = [f.strip() for f in line.split(",")]
                if len(fields) == 2 and fields[0] == pid and fields[1].isdigit():
                    self.peak_mib = max(self.peak_mib, int(fields[1]))

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=15)


def package_version(name: str) -> str:
    """An installed package's version from its metadata ("" if not installed): lpips 0.1.4 has no
    __version__, so p0 to p1 recorded it as ""."""
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return ""


def card_id() -> list[str]:
    """nvidia-smi's selector for Ray's card, so that nothing about another card is read."""
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [f"--id={card}"] if card else []


def driver_version() -> str:
    try:
        out = subprocess.run(["nvidia-smi", *card_id(), "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.split()
        return out[0] if out else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def lpips_weights_present() -> Path:
    torch_home = os.environ.get("TORCH_HOME")
    if not torch_home:
        raise RuntimeError("TORCH_HOME is not set")
    path = Path(torch_home) / "hub" / "checkpoints" / VGG16_FILE
    if not path.is_file():
        raise RuntimeError(f"no LPIPS backbone at {path}; it is fetched ahead, never here")
    return path


def fit(scene_dir: Path, seed: int, recipe: dict, size: int, report: dict, save, visuals: Path | None = None) -> None:
    """Fits the scene, filling in report and calling save() after each evaluation. With visuals, a
    directory, also writes the model and the pictures there at each evaluation (reference/visuals.py), after the
    evaluation's numbers are taken and outside the training time."""
    import random

    import gsplat
    import lpips
    import torch
    from gsplat import csrc  # noqa: F401 - the extension built at install; never the JIT fallback
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import reset_opa

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    report.update({
        "size": size, "recipe": recipe,
        "versions": {"gsplat": gsplat.__version__, "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                     "lpips": package_version("lpips"), "python": platform.python_version(),
                     "driver": driver_version(), "gpu": torch.cuda.get_device_name(0),
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "")},
        "ssim_check_differences": check_ssim_matches(),
    })
    lpips_weights_present()
    lpips_net = lpips.LPIPS(net="vgg", verbose=False).to(dev).eval()

    train = blender.load_split(scene_dir, "train", size)
    test = blender.load_split(scene_dir, "test", size)
    scale = blender.scene_scale(train.c2w) * recipe["scene_scale_factor"]
    report["data"] = {"train_views": len(train.names), "test_views": len(test.names), "scene_scale": scale}
    f32 = dict(dtype=torch.float32, device=dev)
    train_images = torch.as_tensor(train.images, device=dev).float() / 255.0  # loaded once
    train_w2c = torch.as_tensor(train.w2c, **f32)
    test_w2c = torch.as_tensor(test.w2c, **f32)
    K = torch.as_tensor(train.K, **f32)[None]
    options = raster_options(recipe, cameras=1)  # one view per step and per evaluation render
    options["backgrounds"] = torch.as_tensor(options["backgrounds"], **f32)

    points, rgb, log_scales = initial_points(seed, recipe)
    n = points.shape[0]
    sh0 = torch.as_tensor((rgb - 0.5) / SH_C0, **f32)[:, None, :]
    shn = torch.zeros((n, (recipe["sh_degree"] + 1) ** 2 - 1, 3), **f32)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.as_tensor(points, **f32)),
        "scales": torch.nn.Parameter(torch.as_tensor(log_scales, **f32)),
        "quats": torch.nn.Parameter(torch.rand((n, 4), **f32) if recipe.get("init_quats", "random") == "random"
                                    else torch.as_tensor(identity_quats(n), **f32)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), recipe["init_opa"], **f32))),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shn),
    })
    lrs = {"means": recipe["means_lr"] * scale, "scales": recipe["scales_lr"], "quats": recipe["quats_lr"],
           "opacities": recipe["opacities_lr"], "sh0": recipe["sh0_lr"], "shN": recipe["shN_lr"]}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=recipe["adam_eps"])
                  for k, lr in lrs.items()}
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=means_lr_gamma(recipe["max_steps"], recipe))
    strategy = strategy_class(DefaultStrategy, reset_opa, recipe["opacity_reset"])(verbose=False)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scale)

    def render(w2c, sh_degree):
        return rasterize(rasterization, params, w2c, K, size, sh_degree, recipe, options)

    if visuals is not None:
        visual_ids = [visual_files.view_index(test.names, v) for v in visual_files.VIEWS]
        report["visuals"] = {"dir": visuals.name, "views": list(visual_files.VIEWS), "steps": []}

        @torch.no_grad()
        def write_visuals(step: int, sh_degree: int, result: dict) -> None:
            """The model, the four comparisons and, at the last evaluation, the contact sheet."""
            step_dir = visuals / f"step-{step:05d}"
            step_dir.mkdir(parents=True)
            meta = {"scene": scene_dir.name, "seed": seed, "step": step, "sh_degree": sh_degree, "size": size,
                    "K": train.K.tolist(), "recipe": recipe, "gaussians": int(params["means"].shape[0])}
            visual_files.save_model(step_dir / "model.npz", {k: params[k].detach().cpu().numpy()
                                                             for k in visual_files.PARAMS}, meta)
            views, renders = {}, []
            for name, i in zip(visual_files.VIEWS, visual_ids):
                img = render(test_w2c[i:i + 1], sh_degree)[0].clamp(0.0, 1.0)[0].double().cpu().numpy()
                gt = test.images[i]
                # As evaluate() has it: float32 divided by 255, then float64.
                gt_f = (gt.astype(np.float32) / np.float32(255.0)).astype(np.float64)
                views[name] = (gt, img, quality.psnr(img, gt_f), result["psnr_per_view"][i])
                renders.append(img)
            visual_files.write_views(step_dir, views, meta)
            if step == max(recipe["eval_steps"]):
                visual_files.contact_sheet(visuals / f"{scene_dir.name}-s{seed}-contact.png", renders)
            entry = {"step": step, "dir": step_dir.name}
            entry.update(peaks("visuals"))
            entry.update(visual_files.budget_check(visuals))
            report["visuals"]["steps"].append(entry)

    @torch.no_grad()
    def evaluate(step: int, sh_degree: int) -> dict:
        psnrs, ssims, lpipss, lpipss_3dgs = [], [], [], []
        for i in range(len(test.names)):
            img = render(test_w2c[i:i + 1], sh_degree)[0].clamp(0.0, 1.0)
            gt = torch.as_tensor(test.images[i], device=dev).float()[None] / 255.0
            pair = img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)
            lpipss.append(lpips_net(*pair, normalize=True).item())
            lpipss_3dgs.append(lpips_net(*pair, normalize=False).item())
            a, b = img[0].double().cpu().numpy(), gt[0].double().cpu().numpy()
            psnrs.append(quality.psnr(a, b))
            ssims.append(quality.ssim(a, b))
        for i in range(RENDER_WARMUP):
            render(test_w2c[i:i + 1], sh_degree)
        torch.cuda.synchronize()
        times = []
        for i in range(len(test.names)):
            t0 = time.perf_counter()
            render(test_w2c[i:i + 1], sh_degree)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return {"step": step, "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims)),
                "lpips_vgg": float(np.mean(lpipss)), "lpips_vgg_3dgs": float(np.mean(lpipss_3dgs)),
                "psnr_per_view": psnrs,
                "render_ms_median": 1e3 * float(np.median(times)), "render_ms_mean": 1e3 * float(np.mean(times)),
                "gaussians": int(params["means"].shape[0]),
                "means_extent": means_extent(params["means"].detach().cpu().numpy(),
                                             torch.sigmoid(params["opacities"]).detach().cpu().numpy())}

    def peaks(prefix: str) -> dict:
        """Peak memory since the last call, which resets the counters."""
        out = {f"{prefix}_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
               f"{prefix}_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20}
        torch.cuda.reset_peak_memory_stats()
        return out

    torch.cuda.synchronize()
    report["setup_seconds"] = time.perf_counter() - PROCESS_START
    report.update(peaks("setup"))
    gen = torch.Generator().manual_seed(seed)
    views = len(train.names)
    train_seconds = 0.0
    t0 = time.perf_counter()
    for step in range(recipe["max_steps"]):
        if step % views == 0:
            order = torch.randperm(views, generator=gen).tolist()
        i = order[step % views]
        sh_degree = sh_degree_at(step, recipe)
        renders, _, info = render(train_w2c[i:i + 1], sh_degree)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        gt = train_images[i:i + 1]
        l1 = (renders - gt).abs().mean()
        ssim_loss = 1.0 - ssim_torch(renders, gt, recipe["loss_ssim_padding"])
        loss = (1.0 - recipe["ssim_lambda"]) * l1 + recipe["ssim_lambda"] * ssim_loss
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        scheduler.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=recipe["packed"])
        if step + 1 in recipe["eval_steps"]:
            torch.cuda.synchronize()
            train_seconds += time.perf_counter() - t0
            train_peaks = peaks("train")
            result = evaluate(step + 1, sh_degree)
            result.update(train_peaks)
            result.update(peaks("eval"))
            result["train_seconds"] = train_seconds
            result["loss"] = loss.item()
            result["wall_seconds"] = time.perf_counter() - PROCESS_START
            report["evals"].append(result)
            save()
            print(f"step {step + 1}: psnr {result['psnr']:.3f} ssim {result['ssim']:.4f} lpips {result['lpips_vgg']:.4f} "
                  f"train {train_seconds:.1f}s gaussians {result['gaussians']}", file=sys.stderr, flush=True)
            if visuals is not None:
                write_visuals(step + 1, sh_degree, result)
                save()
            t0 = time.perf_counter()
        if step % 1000 == 0 and not math.isfinite(loss.item()):
            raise RuntimeError(f"loss is {loss.item()} at step {step}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=RECIPE["max_steps"])
    ap.add_argument("--eval-steps", type=int, nargs="+", default=RECIPE["eval_steps"])
    ap.add_argument("--size", type=int, default=blender.SIZE)
    ap.add_argument("--opacities-lr", type=float, default=RECIPE["opacities_lr"], help="3DGS: 0.025")
    ap.add_argument("--ssim-padding", choices=CHOICES["loss_ssim_padding"], default=RECIPE["loss_ssim_padding"],
                    help='the loss SSIM; 3DGS: "same"')
    ap.add_argument("--init-colors", choices=CHOICES["init_colors"], default=RECIPE["init_colors"])
    ap.add_argument("--init-quats", choices=CHOICES["init_quats"], default=RECIPE["init_quats"])
    ap.add_argument("--opacity-reset", choices=OPACITY_RESETS, default=RECIPE["opacity_reset"],
                    help='"none" reproduces gsplat 1.5.3 as released, as p0 ran')
    ap.add_argument("--visuals", action="store_true",
                    help="also save the model and pictures at each evaluation, in <out stem>-visuals/")
    args = ap.parse_args(argv)
    if args.size not in SIZES:
        print(f"train_blender: size must be one of {SIZES}", file=sys.stderr)
        return 2
    if not 0 < args.opacities_lr < 1:
        print("train_blender: opacities lr must lie in (0, 1)", file=sys.stderr)
        return 2
    if any(s < 1 or s > args.max_steps for s in args.eval_steps):
        print("train_blender: eval steps must lie in 1..max-steps", file=sys.stderr)
        return 2
    out = Path(args.out)
    visuals = out.with_name(out.stem + "-visuals") if args.visuals else None
    for path in (out, visuals):
        if path is not None and path.exists():
            print(f"train_blender: {path} exists", file=sys.stderr)
            return 2
    recipe = dict(RECIPE, max_steps=args.max_steps, eval_steps=sorted(set(args.eval_steps)),
                  opacity_reset=args.opacity_reset, opacities_lr=args.opacities_lr,
                  loss_ssim_padding=args.ssim_padding, init_colors=args.init_colors, init_quats=args.init_quats)
    report = {"scene": Path(args.scene_dir).name, "seed": args.seed, "complete": False, "evals": []}
    with VramPoller() as poller:
        def save():
            report["nvml_peak_mib"] = poller.peak_mib
            report["max_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            report["total_wall_seconds"] = time.perf_counter() - PROCESS_START
            write_report(out, report)

        try:
            fit(Path(args.scene_dir), args.seed, recipe, args.size, report, save, visuals)
            report["complete"] = True
        except Exception as e:  # noqa: BLE001 - recorded, then the run fails
            report["error"] = f"{type(e).__name__}: {e}"
            report["trace"] = trace_text()
        save()
    return 1 if "error" in report else 0


def write_report(out: Path, report: dict) -> None:
    """Replaces out in one step, so a kill never leaves half a report."""
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    os.replace(tmp, out)


if __name__ == "__main__":
    sys.exit(main())
