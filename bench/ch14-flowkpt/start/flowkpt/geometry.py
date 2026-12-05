"""Landmark files and the crop convention shared by every arm.

The crop is the field's usual protocol: a box from the ground-truth landmarks.
- Take the landmarks' bounding box.
- Add a margin on each side, as a fraction of the box's width (left, right) or height (top, bottom).
- Make it square about its centre, with a whole-pixel origin and side.
- Cut it out of the image, padding with black where it leaves the image, and resize it to image_size.

Training draws the four margins at random (augmentation). Validation and test use one fixed margin
(Config.data.eval_margin), so a sample's crop never changes.

The box is a whole-pixel square, so the resize scales x and y alike. (The source rounded each edge
separately, so its crops could be a pixel off square, and the resize then stretched one axis.) A
landmark maps into the crop by to_crop and back by from_crop, exactly. Model coordinates are the crop's
pixels scaled to [-1, 1] (normalize, denormalize), as in the source's collate.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image


def read_pts(path: str, dtype=np.float32) -> np.ndarray:
    """An ibug .pts file's points, (N, 2), float32 unless dtype says otherwise. A header's n_points, if present,
    must match."""
    with open(path) as f:
        lines = f.read().splitlines()
    declared, points, inside = None, [], False
    for line in lines:
        s = line.strip()
        if s.startswith("n_points"):
            declared = int(s.split(":")[1])
        elif s.startswith("{"):
            inside = True
        elif s.startswith("}"):
            break
        elif inside and s:
            x, y = s.split()[:2]
            points.append((float(x), float(y)))
    if not inside:
        raise ValueError(f"{path}: no point block")
    if declared is not None and declared != len(points):
        raise ValueError(f"{path}: n_points {declared}, found {len(points)}")
    return np.asarray(points, dtype=dtype).reshape(-1, 2)


def fixed_margins(m: float) -> np.ndarray:
    return np.full(4, m, dtype=np.float64)


def random_margins(rng: np.random.Generator, lo: float, hi: float) -> np.ndarray:
    """Left, top, right, bottom, each uniform in [lo, hi]."""
    return rng.uniform(lo, hi, size=4)


def crop_box(keypoints: np.ndarray, margins: np.ndarray) -> np.ndarray:
    """[x0, y0, side]: the square, whole-pixel crop box for these landmarks and margins."""
    kp = np.asarray(keypoints, dtype=np.float64)
    x1, y1 = kp.min(axis=0)
    x2, y2 = kp.max(axis=0)
    w, h = x2 - x1, y2 - y1
    left, top, right, bottom = margins
    x1, x2 = x1 - w * left, x2 + w * right
    y1, y2 = y1 - h * top, y2 + h * bottom
    side = max(1, int(math.ceil(max(x2 - x1, y2 - y1))))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return np.array([math.floor(cx - side / 2), math.floor(cy - side / 2), side], dtype=np.float64)


def crop_image(image: Image.Image, box: np.ndarray, size: int) -> Image.Image:
    """The box cut out of image (black outside it), resized to size x size."""
    x0, y0, side = (int(v) for v in box)
    canvas = Image.new("RGB", (side, side), (0, 0, 0))
    w, h = image.size
    sx1, sy1, sx2, sy2 = max(0, x0), max(0, y0), min(w, x0 + side), min(h, y0 + side)
    if sx2 > sx1 and sy2 > sy1:
        canvas.paste(image.crop((sx1, sy1, sx2, sy2)), (sx1 - x0, sy1 - y0))
    return canvas.resize((size, size), Image.BILINEAR)


def to_crop(keypoints: np.ndarray, box: np.ndarray, size: int) -> np.ndarray:
    """Image pixels to crop pixels."""
    return (np.asarray(keypoints, dtype=np.float64) - box[:2]) * (size / box[2])


def from_crop(keypoints: np.ndarray, box: np.ndarray, size: int) -> np.ndarray:
    """Crop pixels back to image pixels: the inverse of to_crop."""
    return np.asarray(keypoints, dtype=np.float64) * (box[2] / size) + box[:2]


def normalize(crop_kp, size: int):
    """Crop pixels to the model's [-1, 1]."""
    return crop_kp / size * 2.0 - 1.0


def denormalize(model_kp, size: int):
    """The model's [-1, 1] back to crop pixels."""
    return (model_kp + 1.0) / 2.0 * size
