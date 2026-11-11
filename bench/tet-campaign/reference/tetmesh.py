"""The fixed tetrahedral mesh of a scene: a Delaunay tetrahedralization of
seeded random points in the scene's bounding box.

    python3 -I tetmesh.py OUT.npz --scene NAME --points N [--extent 1.5]

The synthetic scenes have no SfM points, so the points are uniform in the
cube [-extent, extent]^3 (one cube, +-1.5, for every scene: a per-scene
shape would be a choice the reference makes per scene). The seed comes from
the scene's name (scene_seed), so each scene has its own mesh and nothing
mesh-specific carries over from the development scene to the gate scene.
The cube's 8 corners are added to the points, so that the mesh's hull is
the cube itself and every ray through the cube is covered.
scipy.spatial.Delaunay (Qhull) builds the tets. Every tet is stored with
positive orientation (det[v1 - v0, v2 - v0, v3 - v0] > 0); neighbors[t, i]
is the tet across the face opposite vertex i, or -1 on the hull. Vertices
and topology never change during a fit.

The .npz holds vertices (float32 [V, 3]), tets (int32 [T, 4]), neighbors
(int32 [T, 4]) and meta (a JSON string: scene, seed, point count, extent, scipy and
numpy versions, counts, the smallest tet volume, and the sha256 of the
arrays), so a rebuild elsewhere can be checked against it. numpy and scipy only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EXTENT = 1.5
SEED_DOMAIN = "aos-ch13-tetmesh"


@dataclass
class TetMesh:
    vertices: np.ndarray  # [V, 3] float32
    tets: np.ndarray  # [T, 4] int32, positively oriented
    neighbors: np.ndarray  # [T, 4] int32, -1 on the hull
    meta: dict


def signed_volumes(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, np.float64)[tets]
    return np.linalg.det(np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], axis=1)) / 6.0


def arrays_sha256(vertices: np.ndarray, tets: np.ndarray, neighbors: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in (vertices, tets, neighbors):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def scene_seed(scene: str) -> int:
    """The mesh seed of a scene: the first 8 bytes of sha256("aos-ch13-tetmesh:<scene>")."""
    return int.from_bytes(hashlib.sha256(f"{SEED_DOMAIN}:{scene}".encode()).digest()[:8], "big")


def build_for_scene(scene: str, points: int, extent: float = EXTENT) -> TetMesh:
    mesh = build(points, scene_seed(scene), extent)
    mesh.meta["scene"] = scene
    return mesh


def build(points: int, seed: int, extent: float = EXTENT) -> TetMesh:
    import scipy
    from scipy.spatial import Delaunay

    if points < 1:
        raise ValueError("want at least one point inside the cube")
    rng = np.random.default_rng(seed)
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * extent
    inside = rng.uniform(-extent, extent, size=(points, 3))
    # float32 first, so that the stored vertices are exactly the ones triangulated.
    vertices = np.concatenate([corners, inside]).astype(np.float32)
    tri = Delaunay(vertices.astype(np.float64))
    tets = tri.simplices.astype(np.int64)
    neighbors = tri.neighbors.astype(np.int64)
    # Swap vertices 2 and 3 (and the faces opposite them) where the orientation is negative.
    flip = signed_volumes(vertices, tets) < 0
    tets[flip, 2], tets[flip, 3] = tets[flip, 3].copy(), tets[flip, 2].copy()
    neighbors[flip, 2], neighbors[flip, 3] = neighbors[flip, 3].copy(), neighbors[flip, 2].copy()
    volumes = signed_volumes(vertices, tets)
    if not (volumes > 0).all():
        raise ValueError("a degenerate tet survived orientation")
    tets32, neighbors32 = tets.astype(np.int32), neighbors.astype(np.int32)
    meta = {"seed": seed, "points": points, "extent": extent, "vertices": int(len(vertices)),
            "tets": int(len(tets)), "min_volume": float(volumes.min()), "total_volume": float(volumes.sum()),
            "scipy": scipy.__version__, "numpy": np.__version__,
            "sha256": arrays_sha256(vertices, tets32, neighbors32)}
    return TetMesh(vertices, tets32, neighbors32, meta)


def save(mesh: TetMesh, path: Path) -> None:
    with open(path, "wb") as f:
        np.savez(f, vertices=mesh.vertices, tets=mesh.tets, neighbors=mesh.neighbors,
                 meta=np.array(json.dumps(mesh.meta, sort_keys=True)))


def load(path: Path, verify: bool = True) -> TetMesh:
    """Reads a mesh; with verify, refuses one whose arrays do not match their recorded hash."""
    with np.load(path, allow_pickle=False) as z:
        mesh = TetMesh(z["vertices"], z["tets"], z["neighbors"], json.loads(str(z["meta"])))
    if verify and arrays_sha256(mesh.vertices, mesh.tets, mesh.neighbors) != mesh.meta["sha256"]:
        raise ValueError(f"{path}: the arrays do not match their recorded sha256")
    return mesh


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--scene", required=True)
    ap.add_argument("--points", type=int, required=True)
    ap.add_argument("--extent", type=float, default=EXTENT)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"tetmesh: {out} exists", file=sys.stderr)
        return 2
    mesh = build_for_scene(args.scene, args.points, args.extent)
    save(mesh, out)
    print(json.dumps(mesh.meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
