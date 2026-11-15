"""Cameras for the render campaign (decision 12), drawn fresh at every evaluation: renderqual's classes and
bench's timed ring. From renderdiff's, which the fit campaign's gate used. Numpy only.

- ring: radius RADIUS around the object, SIZE x SIZE, the centred K (bench times these);
- near: cameras just outside a face of the mesh's box, at a distance d beyond it in NEAR_DEPTH (half of them
  in NEAR_DEPTH_CLOSER), aimed inward; and grazing ones, aimed past the object;
- frame: non-square sizes, an off-centre principal point, a wide and a narrow angle.
So a candidate cannot special-case the ring camera. Every pose keeps every vertex in front of it (the
reference renders cameras outside the mesh), and near and frame poses are redrawn while their candidate
(pixel, tet) pairs exceed PAIR_FACTOR x the ring poses' median, so the reference's own render fits the card.
"""

from __future__ import annotations

import math

import numpy as np

import blender
import tetmesh

SIZE = blender.SIZE
ANGLE = 0.6911112070083618  # NeRF synthetic's camera_angle_x
RADIUS = 4.03
CLASSES = ("ring", "near", "frame")
NEAR_DEPTH = (0.02, 0.2)
NEAR_DEPTH_CLOSER = (0.005, 0.04)
MIN_DEPTH = 1e-3
PAIR_FACTOR = 4.0
REDRAWS = 200


def look_at(position, target, width: int, height: int, angle: float = ANGLE) -> dict:
    """An OpenCV camera at position looking at target, z up (y up if looking along z)."""
    position, target = np.asarray(position, np.float64), np.asarray(target, np.float64)
    forward = (target - position) / np.linalg.norm(target - position)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, forward, position
    return {"w2c": np.linalg.inv(c2w).tolist(), "K": blender.intrinsics(angle, width, height).tolist(),
            "width": width, "height": height}


def sphere_pose(rng, radius: float, elevation=(-0.4, 1.2)) -> np.ndarray:
    az, el = rng.uniform(0, 2 * math.pi), rng.uniform(*elevation)
    return radius * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def screen_boxes(vertices: np.ndarray, tets: np.ndarray, camera: dict) -> tuple:
    """(depths [V], boxes c0, c1, r0, r1 [T]) as the reference's screen_boxes computes them."""
    w2c, K = np.asarray(camera["w2c"]), np.asarray(camera["K"])
    W, H = int(camera["width"]), int(camera["height"])
    cam = vertices.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam[:, 0] / z * K[0, 0] + K[0, 2]
        w = cam[:, 1] / z * K[1, 1] + K[1, 2]
    tu, tw = u[tets], w[tets]
    c0 = np.clip(np.ceil(tu.min(1) - 0.5), 0, None)
    c1 = np.clip(np.floor(tu.max(1) - 0.5), None, W - 1)
    r0 = np.clip(np.ceil(tw.min(1) - 0.5), 0, None)
    r1 = np.clip(np.floor(tw.max(1) - 0.5), None, H - 1)
    return z, (c0, c1, r0, r1)


def candidate_pairs(vertices: np.ndarray, tets: np.ndarray, camera: dict) -> int:
    """The (pixel, tet) candidate pairs of a frame: the pixel centres in each tet's screen box."""
    _, (c0, c1, r0, r1) = screen_boxes(vertices, tets, camera)
    return int((np.clip(c1 - c0 + 1, 0, None) * np.clip(r1 - r0 + 1, 0, None)).sum())


def min_depth(vertices: np.ndarray, camera: dict) -> float:
    w2c = np.asarray(camera["w2c"])
    return float((vertices.astype(np.float64) @ w2c[2, :3] + w2c[2, 3]).min())


def ring_pose(rng) -> dict:
    return look_at(sphere_pose(rng, RADIUS, (0.05, 1.3)), [0, 0, 0], SIZE, SIZE)


def near_pose(rng, vertices: np.ndarray, grazing: bool, closer: bool = False) -> dict:
    """A close camera: a distance d in NEAR_DEPTH (NEAR_DEPTH_CLOSER with closer) beyond a face of the
    mesh's box, looking in along the face's normal, tilted by at most 0.4 d (so the box's far corners
    stay in front); or a grazing one, outside the box's corner sphere, aimed past the object's side."""
    if grazing:
        pos = sphere_pose(rng, rng.uniform(2.8, 3.5), (-0.2, 0.9))
        side = np.cross(pos, [0.0, 0.0, 1.0])
        target = side / np.linalg.norm(side) * rng.uniform(0.6, 1.2) * rng.choice([-1.0, 1.0])
        return look_at(pos, target, SIZE, SIZE)
    axis = np.eye(3)[rng.integers(3)] * rng.choice([-1.0, 1.0])
    face = np.abs(vertices.astype(np.float64) @ axis).max() if len(vertices) else tetmesh.EXTENT
    d = rng.uniform(*(NEAR_DEPTH_CLOSER if closer else NEAR_DEPTH))
    inplane = 1 - np.abs(axis)
    pos = axis * (face + d) + rng.uniform(-0.8, 0.8, 3) * inplane
    tilt = rng.normal(size=3) * inplane
    tilt *= rng.uniform(0, 0.4 * d) / max(np.linalg.norm(tilt), 1e-12)
    return look_at(pos, pos - axis + tilt, SIZE, SIZE)


def frame_pose(rng, k: int) -> dict:
    pos = sphere_pose(rng, RADIUS, (0.05, 1.3))
    kind = k % 6
    if kind in (0, 1):
        w, h = (400, 300) if kind == 0 else (320, 400)
        return look_at(pos, [0, 0, 0], w, h)
    if kind in (2, 3):
        cam = look_at(pos, [0, 0, 0], SIZE, SIZE)
        sign = 1.0 if kind == 2 else -1.0
        cam["K"][0][2] += sign * 0.15 * SIZE
        cam["K"][1][2] -= sign * 0.15 * SIZE
        return cam
    return look_at(pos, [0, 0, 0], SIZE, SIZE, angle=1.2 if kind == 4 else 0.35)


def draw(rng, vertices: np.ndarray, tets: np.ndarray, counts: dict, capped: bool = True) -> dict:
    """{"poses": [(class, camera, pairs)], "cap": pairs or None, "redraws": n}. Ring poses first: their
    median sets the cap for the rest."""
    poses, redraws = [], 0

    def ok(cam, cap):
        if min_depth(vertices, cam) <= MIN_DEPTH:
            return None
        pairs = candidate_pairs(vertices, tets, cam)
        return pairs if cap is None or pairs <= cap else None

    for _ in range(counts.get("ring", 0)):
        cam = ring_pose(rng)
        poses.append(("ring", cam, candidate_pairs(vertices, tets, cam)))
    cap = PAIR_FACTOR * float(np.median([p for _, _, p in poses])) if capped and poses else None
    close = counts.get("near", 0) - counts.get("near", 0) // 3
    makers = [("near", lambda k: near_pose(rng, vertices, grazing=k >= close, closer=k < (close + 1) // 2)),
              ("frame", lambda k: frame_pose(rng, k))]
    for cls, make in makers:
        for k in range(counts.get(cls, 0)):
            for _ in range(REDRAWS):
                cam = make(k)
                pairs = ok(cam, cap)
                if pairs is not None:
                    break
                redraws += 1
            else:
                raise RuntimeError(f"no {cls} pose within {REDRAWS} draws (cap {cap})")
            poses.append((cls, cam, pairs))
    return {"poses": poses, "cap": cap, "redraws": redraws}
