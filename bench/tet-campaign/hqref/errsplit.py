"""Where a fit's test error is (BAR.md): each test pixel in one of three disjoint classes, and each class's share
of the squared error. numpy and Pillow only, no card. Study code: it reads the test photos and score.py's saved
renders, and writes under reports/, never into reference/ or a round.

    python3 -I errsplit.py --scene-dir DIR --renders test-012000.npz [--renders ...] --out DIR
        [--figure-views r_0,r_50] [--split test|train]

At the renders' size, from each photo of --split (test by default; train for score.py --split-renders' train and
held-out renders, MEMO-edges.md's free check):
- alpha: the RGBA file's alpha, box-averaged as blender.load_split averages colour;
- edges: pixels within EDGE_RADIUS (a square) of an image edge, where the Sobel gradient of the photo's grey level
  (as blender loads it, on white) is at least EDGE_GRADIENT, or of the mask's border (alpha strictly between
  ALPHA_EMPTY and ALPHA_FULL);
- outside: not edges, alpha below ALPHA_EMPTY (the background: error there is fog or floaters);
- inside: the rest, the object's flat regions (error there is colour or texture).
Per renders file and class: the pixel share, the share of the summed squared error, the class's own PSNR, and the
mean over views of the PSNR each view would have with that class's error removed (score.py's mean of per-view
PSNR, so the gain is in the same units as the study's test PSNR; the renders are score.py's uint8
copies, so the PSNR can differ from score.py's in the second decimal). Outside, the share of its squared error
where the render is darker than the photo (something there that should not be). Per renders file also edge_parts: the edges class split into rim (within EDGE_RADIUS of the silhouette) and
interior (colour and shading edges inside the object). OUT/errsplit.json, and with --figure-views
OUT/<view>-<iteration>.png: photo | render | classes (outside grey, edges red, inside blue) | squared error.
Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402

ALPHA_EMPTY = 0.01
ALPHA_FULL = 0.99
EDGE_GRADIENT = 0.1  # Sobel magnitude over 8: a step of 0.1 in grey level across one pixel gives about 0.1
EDGE_RADIUS = 2
CLASSES = ("outside", "edges", "inside")
PSNR_CAP = 99.0  # a view with no error left
FORMAT = "aos-ch13-hqref-errsplit-1"


def alphas(scene_dir: Path, split: str, size: int, names) -> dict:
    """{name: alpha [size, size]} of the split's named photos."""
    from PIL import Image
    out = {}
    for name in names:
        with Image.open(Path(scene_dir) / name) as im:
            a = np.asarray(im.convert("RGBA"))[..., 3].astype(np.float64) / 255.0
        h, w = a.shape
        if h % size or w % size:
            raise ValueError(f"{name}: {w}x{h} is not a multiple of {size}")
        out[name] = a.reshape(size, h // size, size, w // size).mean(axis=(1, 3))
    return out


def sobel(grey: np.ndarray) -> np.ndarray:
    """The Sobel gradient magnitude over 8 (edge-replicated), so a unit step across a pixel gives about 1/2 to 1."""
    p = np.pad(grey, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy) / 8.0


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask.copy()
    p = np.pad(mask, radius)
    H, W = mask.shape
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out |= p[dy:dy + H, dx:dx + W]
    return out


def classes(photo: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """[H, W] class index into CLASSES of a photo [H, W, 3] in [0, 1] on white and its alpha [H, W]."""
    grey = photo.mean(axis=2)
    edge = (sobel(grey) >= EDGE_GRADIENT) | ((alpha > ALPHA_EMPTY) & (alpha < ALPHA_FULL))
    edge = dilate(edge, EDGE_RADIUS)
    out = np.full(alpha.shape, CLASSES.index("inside"), np.int8)
    out[(alpha < ALPHA_EMPTY) & ~edge] = CLASSES.index("outside")
    out[edge] = CLASSES.index("edges")
    return out


def edge_parts(photos, renders, alpha_maps) -> dict:
    """The edges class split in two: "rim", edge pixels within EDGE_RADIUS of the silhouette (where the mask
    at alpha 0.5 changes, or alpha is partial), and "interior", the rest (colour and shading edges inside the object, the ball's stripes). Per part:
    pixel share of the edges, error share of the edges' error, PSNR."""
    rim_px = rim_sse = int_px = int_sse = 0.0
    for photo, img, a in zip(photos, renders, alpha_maps):
        edges = classes(photo, a) == CLASSES.index("edges")
        solid = a >= 0.5
        silhouette = (dilate(solid, 1) & dilate(~solid, 1)) | (
            (a > ALPHA_EMPTY) & (a < ALPHA_FULL))
        border = dilate(silhouette, EDGE_RADIUS)
        err = ((img - photo) ** 2).mean(axis=2)
        rim, interior = edges & border, edges & ~border
        rim_px += rim.sum()
        int_px += interior.sum()
        rim_sse += err[rim].sum()
        int_sse += err[interior].sum()
    px, sse = rim_px + int_px, rim_sse + int_sse
    return {name: {"pixel_share": float(n / px) if px else 0.0, "error_share": float(e / sse) if sse else 0.0,
                   "psnr": psnr_of(e / n) if n else None}
            for name, n, e in (("rim", rim_px, rim_sse), ("interior", int_px, int_sse))}


def psnr_of(mse: float) -> float:
    return PSNR_CAP if mse <= 10 ** (-PSNR_CAP / 10) else -10.0 * math.log10(mse)


def split(photos, renders, alpha_maps) -> dict:
    """The classes' shares over views: photos and renders [N, H, W, 3] in [0, 1], alpha_maps [N, H, W]."""
    n = len(photos)
    pixels = {c: 0 for c in CLASSES}
    sse = {c: 0.0 for c in CLASSES}
    dark = 0.0
    without = {c: [] for c in CLASSES}
    views = []
    for k in range(n):
        cls = classes(photos[k], alpha_maps[k])
        err = ((renders[k] - photos[k]) ** 2).mean(axis=2)  # per pixel, over the channels: quality.psnr's MSE
        total = float(err.sum())
        row = {"psnr": psnr_of(total / err.size)}
        for i, c in enumerate(CLASSES):
            m = cls == i
            e = float(err[m].sum())
            pixels[c] += int(m.sum())
            sse[c] += e
            without[c].append(psnr_of((total - e) / err.size))
            row[c] = {"pixels": int(m.sum()), "sse": e}
        out_m = cls == CLASSES.index("outside")
        darker = renders[k].mean(axis=2) < photos[k].mean(axis=2)
        dark += float(err[out_m & darker].sum())
        views.append(row)
    all_pixels, all_sse = sum(pixels.values()), sum(sse.values())
    mean_psnr = float(np.mean([v["psnr"] for v in views]))
    result = {"views": n, "psnr": mean_psnr, "classes": {}}
    for c in CLASSES:
        result["classes"][c] = {
            "pixel_share": pixels[c] / all_pixels,
            "error_share": sse[c] / all_sse if all_sse else 0.0,
            "psnr": psnr_of(sse[c] / pixels[c]) if pixels[c] else None,
            "psnr_without": float(np.mean(without[c])),
            "gain_db": float(np.mean(without[c])) - mean_psnr,
        }
    result["outside_darker_share"] = dark / sse["outside"] if sse["outside"] else 0.0
    result["edge_parts"] = edge_parts(photos, renders, alpha_maps)
    result["per_view"] = views
    return result


def figure(photo, render, cls) -> np.ndarray:
    """photo | render | classes | squared error (scaled so that 0.1 RMS is full), [H, 4W, 3] uint8."""
    colours = np.array([[0.75, 0.75, 0.75], [0.85, 0.15, 0.1], [0.15, 0.3, 0.85]])
    err = ((render - photo) ** 2).mean(axis=2)
    heat = np.clip(err / 0.01, 0, 1)[..., None] * np.array([1.0, 0.9, 0.2])
    row = np.concatenate([photo, render, colours[cls], heat], axis=1)
    return np.clip(np.rint(row * 255), 0, 255).astype(np.uint8)


def run(scene_dir: Path, renders_files, out: Path, figure_views=(), split_name: str = "test") -> dict:
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    if split_name not in ("test", "train"):
        raise ValueError("split is test or train")
    report = {"format": FORMAT, "scene": Path(scene_dir).name, "split": split_name,
              "thresholds": {"alpha_empty": ALPHA_EMPTY, "alpha_full": ALPHA_FULL, "edge_gradient": EDGE_GRADIENT,
                             "edge_radius": EDGE_RADIUS},
              "renders": {}}
    for path in renders_files:
        with np.load(path) as z:
            names, imgs = [str(x) for x in z["names"]], z["images"]
        size = imgs.shape[1]
        data = blender.load_split(scene_dir, split_name, size)
        index = {name: i for i, name in enumerate(data.names)}
        missing = [n for n in names if n not in index]
        if missing:
            raise ValueError(f"{path}: views not in the {split_name} split: {missing[:3]}")
        photos = np.stack([data.images[index[n]] for n in names]).astype(np.float64) / 255.0
        renders = imgs.astype(np.float64) / 255.0
        amap = alphas(scene_dir, split_name, size, names)
        a = np.stack([amap[n] for n in names])
        res = split(photos, renders, a)
        res["names"] = [Path(n).stem for n in names]
        report["renders"][Path(path).name] = res
        for k, n in enumerate(names):
            view = Path(n).stem
            if view in figure_views:
                img = figure(photos[k], renders[k], classes(photos[k], a[k]))
                Image.fromarray(img).save(out / f"{view}-{Path(path).stem}.png")
    (out / "errsplit.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--renders", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure-views", default="")
    ap.add_argument("--split", choices=("test", "train"), default="test")
    args = ap.parse_args(argv)
    try:
        report = run(Path(args.scene_dir), [Path(r) for r in args.renders], Path(args.out),
                     tuple(v for v in args.figure_views.split(",") if v), args.split)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"errsplit: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps({name: {c: {k: round(v, 4) for k, v in r["classes"][c].items() if v is not None}
                             for c in CLASSES} | {"psnr": round(r["psnr"], 3)}
                      for name, r in report["renders"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
