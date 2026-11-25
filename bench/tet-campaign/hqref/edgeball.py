"""The edge ball (MEMO-edges.md, Book 2026-11-24): an analytic scene whose edges do not lie on any tet's faces, to
gate edge levers on the CPU. The old ball's photos were rendered from a tet mesh, so its truth's boundaries were
tet faces; this one is ray-cast in numpy from solids:
- a slab (box A), a second box (B) turned 30 degrees about the vertical and standing on A, and a row of six studs
  (capped vertical cylinders) on A's top, away from B;
- every face a flat colour crossed by sharp stripes in a second colour (colour edges as well as silhouettes), the
  studs one colour with a ring;
- view-independent shading, 0.35 + 0.65 max(0, n . L), so the cylinders carry smooth shading ramps.
The photos are rendered at SUB times the size, one ray per pixel centre, and blender.load_split box-averages them
to the size, as Blender's 800 px renders are averaged to 400. RGBA, straight colour, alpha the coverage.

    write_scene(root, size, train, test, ...) -> the scene directory (transforms_{train,test}.json and PNGs)

Train cameras on three rings (elevations 0.15, 0.45, 0.8 rad), test cameras on the same rings at other azimuths; HOLD are the train views held out (every sixth, from the fourth), as HOLDOUT is lego's.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

SUB = 8
RADIUS = 3.2  # outside the mesh's cube (half edge 1.5): tetref renders cameras outside the mesh
SCALE = 1.4  # the solids below are drawn this much larger
ANGLE = 0.6911112070083618  # lego's camera_angle_x
LIGHT = np.array([0.4, -0.3, 0.86]) / np.linalg.norm([0.4, -0.3, 0.86])
TRAIN, TEST = 36, 16
HOLD = list(range(3, TRAIN, 6))


def camera_gl(angle: float, elevation: float, radius: float = RADIUS) -> np.ndarray:
    """An OpenGL camera-to-world matrix (Blender's convention) at the given ring angle, looking at the origin."""
    pos = radius * np.array([math.cos(elevation) * math.cos(angle), math.cos(elevation) * math.sin(angle),
                             math.sin(elevation)])
    back = pos / np.linalg.norm(pos)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, back, pos
    return m


def rotation_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


# (centre, half sizes, rotation, base colour, stripe colour, stripe frequency along the face's first axis)
BOXES = [
    (np.array([0.0, 0.0, -0.15]), np.array([0.5, 0.34, 0.15]), rotation_z(0.0),
     np.array([0.85, 0.72, 0.25]), np.array([0.25, 0.3, 0.75]), 2.5),
    (np.array([0.18, -0.02, 0.13]), np.array([0.2, 0.17, 0.13]), rotation_z(30.0),
     np.array([0.8, 0.3, 0.25]), np.array([0.95, 0.95, 0.9]), 3.5),
]
STUD_RADIUS, STUD_TOP = 0.055, 0.07
STUDS = [np.array([x, y]) for x in (-0.36, -0.2) for y in (-0.18, 0.0, 0.18)]
STUD_COLOUR, RING_COLOUR = np.array([0.3, 0.7, 0.35]), np.array([0.1, 0.15, 0.1])


def hit_box(o, d, centre, half, rot):
    """(t [N], normal [N, 3], local point [N, 3]) of each ray's entry into the box, t inf where it misses."""
    lo, ld = (o - centre) @ rot, d @ rot  # rot's columns are the box axes: local = world @ rot
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (-half - lo) / ld, (half - lo) / ld
    tmin, tmax = np.minimum(t1, t2), np.maximum(t1, t2)
    tmin = np.where(np.isnan(tmin), -np.inf, tmin)
    tmax = np.where(np.isnan(tmax), np.inf, tmax)
    t_in, t_out = tmin.max(1), tmax.min(1)
    hit = (t_in <= t_out) & (t_out > 0) & (t_in > 0)
    axis = tmin.argmax(1)
    n_local = np.zeros_like(lo)
    n_local[np.arange(len(lo)), axis] = -np.sign(ld[np.arange(len(lo)), axis])
    p_local = lo + t_in[:, None] * ld
    return np.where(hit, t_in, np.inf), n_local @ rot.T, p_local, axis


def hit_stud(o, d, xy):
    """(t, normal, ring) of a vertical cylinder of STUD_RADIUS from z 0 to STUD_TOP, with its top cap."""
    ox, oy = o[:, 0] - xy[0], o[:, 1] - xy[1]
    a = d[:, 0] ** 2 + d[:, 1] ** 2
    b = 2 * (ox * d[:, 0] + oy * d[:, 1])
    c = ox ** 2 + oy ** 2 - STUD_RADIUS ** 2
    disc = b * b - 4 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        z = o[:, 2] + ts * d[:, 2]
        side = (disc >= 0) & (a > 0) & (ts > 0) & (z >= 0) & (z <= STUD_TOP)
        tc = (STUD_TOP - o[:, 2]) / d[:, 2]
        px, py = ox + tc * d[:, 0], oy + tc * d[:, 1]
        cap = (tc > 0) & (px ** 2 + py ** 2 <= STUD_RADIUS ** 2) & (d[:, 2] < 0)
    t_side = np.where(side, ts, np.inf)
    t_cap = np.where(cap, tc, np.inf)
    t = np.minimum(t_side, t_cap)
    n = np.zeros_like(o)
    on_side = t_side < t_cap
    n[on_side, 0], n[on_side, 1] = (ox + ts * d[:, 0])[on_side] / STUD_RADIUS, (oy + ts * d[:, 1])[on_side] / STUD_RADIUS
    n[~on_side, 2] = 1.0
    r = np.sqrt(np.where(on_side, 0.0, px ** 2 + py ** 2))
    zs = np.where(on_side, z, STUD_TOP)
    ring = np.where(on_side, np.abs(zs - 0.5 * STUD_TOP) < 0.012, (r > 0.55 * STUD_RADIUS) & (r < 0.75 * STUD_RADIUS))
    return t, n, ring


def shade(o, d):
    """(rgb [N, 3], alpha [N]) of rays o + t d: the nearest solid's colour, shaded; white and 0 where none."""
    n_rays = len(d)
    best = np.full(n_rays, np.inf)
    rgb = np.ones((n_rays, 3))
    for centre, half, rot, base, stripe, freq in BOXES:
        t, n, p, axis = hit_box(o, d, centre, half, rot)
        # the stripe runs across the face's first in-plane axis
        u = np.where(axis == 0, p[:, 1], p[:, 0])
        on = (np.floor((u + 1.0) * freq) % 2 == 1)[:, None]
        colour = np.where(on, stripe, base)
        take = t < best
        best = np.where(take, t, best)
        rgb = np.where(take[:, None], colour * (0.35 + 0.65 * np.clip(n @ LIGHT, 0, 1))[:, None], rgb)
    for xy in STUDS:
        t, n, ring = hit_stud(o, d, xy)
        colour = np.where(ring[:, None], RING_COLOUR, STUD_COLOUR)
        take = t < best
        best = np.where(take, t, best)
        rgb = np.where(take[:, None], colour * (0.35 + 0.65 * np.clip(n @ LIGHT, 0, 1))[:, None], rgb)
    return rgb, np.isfinite(best).astype(np.float64)


def render(c2w_gl: np.ndarray, size: int, sub: int = SUB) -> np.ndarray:
    """[size * sub, size * sub, 4] RGBA in [0, 1], one ray per pixel centre at the fine size."""
    big = size * sub
    f = 0.5 * big / math.tan(0.5 * ANGLE)
    jj, ii = np.meshgrid(np.arange(big) + 0.5, np.arange(big) + 0.5)
    cam = np.stack([(jj - 0.5 * big) / f, -(ii - 0.5 * big) / f, -np.ones_like(jj)], -1).reshape(-1, 3)
    d = cam @ c2w_gl[:3, :3].T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    o = np.broadcast_to(c2w_gl[:3, 3], d.shape).copy()
    rgb, alpha = shade(o / SCALE, d)  # the solids at SCALE: the same rays against solids shrunk by 1 / SCALE
    return np.concatenate([rgb, alpha[:, None]], 1).reshape(big, big, 4)


def cameras(split: str, n: int) -> list:
    if split == "train":
        rings = (0.15, 0.45, 0.8)
        return [camera_gl(2 * math.pi * (k // 3) / (n // 3) + 0.4 * (k % 3), rings[k % 3]) for k in range(n)]
    # test views on the train rings, at azimuths between the train views': lego's test and train cameras cover the
    # same sphere (views off the rings saw floaters no train or held-out view could, a test-only class of error)
    rings = (0.15, 0.45, 0.8)
    return [camera_gl(2 * math.pi * k / n + 0.21, rings[k % 3]) for k in range(n)]


def write_scene(root: Path, size: int = 48, train: int = TRAIN, test: int = TEST, sub: int = SUB,
                name: str = "edgeball") -> Path:
    from PIL import Image
    out = Path(root) / name
    if (out / "transforms_test.json").exists():
        return out
    for split, n in (("train", train), ("test", test)):
        (out / split).mkdir(parents=True, exist_ok=True)
        frames = []
        for k, c2w in enumerate(cameras(split, n)):
            rgba = render(c2w, size, sub)
            Image.fromarray(np.clip(np.rint(rgba * 255), 0, 255).astype(np.uint8), "RGBA").save(out / split / f"r_{k}.png")
            frames.append({"file_path": f"./{split}/r_{k}", "transform_matrix": c2w.tolist()})
        (out / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": ANGLE, "frames": frames}))
    return out
