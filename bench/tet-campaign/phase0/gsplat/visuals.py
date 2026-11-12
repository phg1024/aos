"""Phase 0's pictures and saved models: numpy and Pillow only, so that everything here is tested
without a GPU. train_blender.py --visuals and render_gaussians.py both write through it.

For one fit at one evaluation step, in <run>/<scene>-s<seed>-visuals/step-<step>/:
  model.npz         the Gaussians' parameters as the optimizer holds them (log scales, logit
                    opacities, unnormalized quaternions; sh0 and shN), with the recipe, the step,
                    the SH degree and the intrinsics; shN as float16, the rest float32 (see below)
  <view>.png        ground truth | render | error, side by side at the native size (1200 x 400)
  views.json        each view's PSNR, the error's fixed scale and colormap, and the layout
and, at the last evaluation step, <scene>-s<seed>-contact.png in the visuals directory: the
renders of the four views side by side.

Size. A Gaussian is 59 numbers; shN is 45 of them. Saved as float16, shN costs 90 bytes and the
rest 56, so 146 bytes a Gaussian a step instead of 236: about 37 MB for 250,000 Gaussians, before
compression. shN's float16 rounding (relative 5e-4) is far below what the eye or PSNR at 8 bits
can see, but a render from model.npz is close to the trainer's, not bit-equal. The PNGs are
about 1 MB a view. budget_check() reports a fit's total against VISUALS_BUDGET.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VIEWS = ("r_0", "r_50", "r_100", "r_150")
ERROR_MAX = 0.25
# Inferno at five stops, interpolated linearly in RGB.
COLORMAP = np.array([[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]], np.float64)
LAYOUT = ["ground truth", "render", "error: mean over RGB of |render - ground truth|, images in [0, 1]"]
PARAMS = ("means", "quats", "scales", "opacities", "sh0", "shN")
HALF = ("shN",)
VISUALS_BUDGET = 90 * 2 ** 20
MODEL_FORMAT = "aos-ch13-gsplat-1"


def view_index(names: list, view: str) -> int:
    """The index of a view ("r_0") among a split's names ("test/r_0.png")."""
    matches = [i for i, n in enumerate(names) if Path(n).stem == view]
    if len(matches) != 1:
        raise ValueError(f"view {view}: {len(matches)} matches among {len(names)} names")
    return matches[0]


def to_uint8(img: np.ndarray) -> np.ndarray:
    """An image in [0, 1] as uint8, rounded as blender.py rounds the ground truth."""
    return np.clip(np.rint(np.asarray(img, np.float64) * 255.0), 0, 255).astype(np.uint8)


def heat(err: np.ndarray, top: float = ERROR_MAX) -> np.ndarray:
    """[H, W] errors as [H, W, 3] uint8 colors on the fixed scale 0..top, clipped above."""
    t = np.clip(np.asarray(err, np.float64) / top, 0.0, 1.0) * (len(COLORMAP) - 1)
    lo = np.minimum(np.floor(t).astype(int), len(COLORMAP) - 2)
    frac = (t - lo)[..., None]
    return to_uint8((COLORMAP[lo] * (1.0 - frac) + COLORMAP[lo + 1] * frac) / 255.0)


def comparison(gt: np.ndarray, render: np.ndarray, top: float = ERROR_MAX) -> np.ndarray:
    """Ground truth (uint8) | render (float in [0, 1]) | error heat, side by side."""
    gt_f = np.asarray(gt, np.float64) / 255.0
    render = np.asarray(render, np.float64)
    if gt_f.shape != render.shape or render.ndim != 3 or render.shape[2] != 3:
        raise ValueError(f"shapes {gt_f.shape} and {render.shape}")
    err = np.abs(render - gt_f).mean(axis=2)
    return np.concatenate([np.asarray(gt, np.uint8), to_uint8(render), heat(err, top)], axis=1)


def write_png(path: Path, img: np.ndarray) -> None:
    from PIL import Image
    Image.fromarray(np.asarray(img, np.uint8), "RGB").save(path, format="PNG", optimize=True)


def write_views(out_dir: Path, views: dict, meta: dict) -> dict:
    """views: {name: (gt uint8, render float, psnr, psnr from the fit's report or None)}. Writes one
    comparison PNG per view and views.json; returns the sidecar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    side = dict(meta, layout=LAYOUT, error={"scale": [0.0, ERROR_MAX], "clipped_above": True,
                                            "colormap": "inferno, 5 stops, linear in RGB"}, views={})
    for name, (gt, render, psnr, psnr_report) in views.items():
        write_png(out_dir / f"{name}.png", comparison(gt, render))
        side["views"][name] = {"file": f"{name}.png", "psnr": psnr, "psnr_in_report": psnr_report}
    (out_dir / "views.json").write_text(json.dumps(side, indent=2) + "\n")
    return side


def contact_sheet(path: Path, renders: list) -> None:
    """The renders (float in [0, 1]) side by side at their native size."""
    write_png(path, np.concatenate([to_uint8(r) for r in renders], axis=1))


def save_model(path: Path, params: dict, meta: dict) -> None:
    """params: name -> numpy array, as the optimizer holds them. meta: JSON-able."""
    arrays = {k: np.asarray(params[k], np.float16 if k in HALF else np.float32) for k in PARAMS}
    meta = dict(meta, format=MODEL_FORMAT, half=list(HALF),
                activations={"scales": "exp", "opacities": "sigmoid", "quats": "normalized by gsplat",
                             "colors": "concat(sh0, shN) along dim 1, SH coefficients"})
    np.savez_compressed(path, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)


def load_model(path: Path) -> tuple:
    """(params as float32 numpy arrays, meta). Refuses another format."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format") != MODEL_FORMAT:
            raise ValueError(f"{path}: format {meta.get('format')!r}, want {MODEL_FORMAT}")
        params = {k: z[k].astype(np.float32) for k in PARAMS}
    return params, meta


def tree_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def budget_check(path: Path, budget: int = VISUALS_BUDGET) -> dict:
    size = tree_bytes(path)
    return {"bytes": size, "budget_bytes": budget, "over_budget": size > budget}
