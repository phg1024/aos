"""Reads a NeRF synthetic (Blender) scene at the campaign's resolution.

Each split's transforms_<split>.json gives camera_angle_x and, per frame, a
camera-to-world matrix in Blender's OpenGL convention (x right, y up, the
camera looking down -z) and an RGBA PNG at 800 x 800. This module returns
OpenCV-convention cameras (x right, y down, looking down +z), which gsplat
and the tet renderer both use, and images composited on white at full
resolution and then box-averaged to the target size, which equals averaging
premultiplied colors. The result is rounded to 8 bits, as an image file of
that size would be. numpy and Pillow only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIZE = 400
BACKGROUND = 1.0  # white

# Flips y and z: OpenGL camera axes to OpenCV's.
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


@dataclass
class Split:
    names: list[str]
    images: np.ndarray  # [N, H, W, 3] uint8, composited on white
    c2w: np.ndarray  # [N, 4, 4] float64, OpenCV convention
    w2c: np.ndarray  # [N, 4, 4] float64, OpenCV convention
    K: np.ndarray  # [3, 3] float64, the same for every frame
    width: int
    height: int


def intrinsics(camera_angle_x: float, width: int, height: int) -> np.ndarray:
    """Pinhole intrinsics with the principal point at the image center (pixel centers at +0.5)."""
    focal = 0.5 * width / math.tan(0.5 * camera_angle_x)
    return np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]])


def opengl_to_opencv(c2w_gl: np.ndarray) -> np.ndarray:
    """A camera-to-world matrix with the camera's y and z axes flipped."""
    return np.asarray(c2w_gl, dtype=np.float64) @ GL_TO_CV


def composite_and_downsample(rgba: np.ndarray, size: int) -> np.ndarray:
    """An [H, W, 4] uint8 RGBA image as [size, size, 3] uint8 on white; H and W must be multiples of size."""
    h, w, c = rgba.shape
    if c != 4:
        raise ValueError(f"want RGBA, got {c} channels")
    if h % size or w % size:
        raise ValueError(f"{w}x{h} is not a multiple of {size}")
    x = rgba.astype(np.float64) / 255.0
    rgb = x[..., :3] * x[..., 3:4] + BACKGROUND * (1.0 - x[..., 3:4])
    fy, fx = h // size, w // size
    rgb = rgb.reshape(size, fy, size, fx, 3).mean(axis=(1, 3))
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def read_frames(scene_dir: Path, split: str) -> tuple[float, list[dict]]:
    meta = json.loads((Path(scene_dir) / f"transforms_{split}.json").read_text())
    return float(meta["camera_angle_x"]), meta["frames"]


def load_split(scene_dir: Path, split: str, size: int = SIZE, with_images: bool = True) -> Split:
    """Cameras, and unless with_images is false the images, of one split."""
    from PIL import Image

    scene_dir = Path(scene_dir)
    angle, frames = read_frames(scene_dir, split)
    names, images, c2ws = [], [], []
    for frame in frames:
        rel = frame["file_path"].removeprefix("./") + ".png"
        names.append(rel)
        c2ws.append(opengl_to_opencv(np.array(frame["transform_matrix"], dtype=np.float64)))
        if with_images:
            with Image.open(scene_dir / rel) as im:
                images.append(composite_and_downsample(np.asarray(im.convert("RGBA")), size))
    c2w = np.stack(c2ws)
    return Split(names=names,
                 images=np.stack(images) if with_images else np.zeros((0, size, size, 3), np.uint8),
                 c2w=c2w, w2c=np.linalg.inv(c2w), K=intrinsics(angle, size, size), width=size, height=size)


def scene_scale(c2w: np.ndarray) -> float:
    """gsplat's scene scale for a set of cameras: the largest distance of a center from their mean."""
    centers = c2w[:, :3, 3]
    return float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())
