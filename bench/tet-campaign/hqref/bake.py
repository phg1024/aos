"""Bake a per-vertex density model to per-tet density (decision 22's port plan in MEMO-edges.md: what a candidate that
bakes keeps, for D2 and D5). numpy and torch on the CPU, no card. Study code: it reads a fitted model and its mesh and
writes a per-tet model in tetloop's format beside the same per-tet colour, under reports/ or the study's scratch,
never into reference/ or a round.

    python3 -I bake.py --mesh MESH.npz --model MODEL.npz --out BAKED.npz [--mode volume|centroid]

Each tet's sigma from its four corners' log densities l (each clamped to [-LOG_MAX, LOG_MAX] first, as vdensity
renders them):
- volume: the mean of exp(l) over the tet's volume, l affine inside it. By the Hermite-Genocchi formula that mean is
  3! times the divided difference of exp at the four corner values, which is entry (0, 3) of the exponential of the
  4x4 bidiagonal matrix with the values on its diagonal and ones above it (Opitz). That is exact to rounding for any
  spread, equal values included (the tet's sigma is then exp(l)). The default: it keeps the tet's integrated density.
- centroid: exp of the corners' mean, sigma at the centroid (fit.Fit.sigma's view of a vertex model). Never more than
  volume's (Jensen).
The raw density written is softplus^-1(sigma) in float64, then float32, as fit.py saves a log-density fit. The meta
keeps the source's (recipe, iterations, mesh_sha256) and adds baked: {mode, model}. Prints a JSON summary (tets, the
corner spread of l, sigma's quantiles). Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import tetloop  # noqa: E402
import tetmesh  # noqa: E402
import vdensity  # noqa: E402

MODES = ("volume", "centroid")
CHUNK = 1 << 20


def volume_mean_exp(corners: np.ndarray) -> np.ndarray:
    """[T] float64: the mean over each tet of exp(l), l affine with the given corner values [T, 4]."""
    import torch
    x = np.asarray(corners, np.float64)
    top = x.max(axis=1, keepdims=True)  # exp(top) * mean(exp(l - top)): the matrix entries stay at most 1
    out = np.empty(len(x))
    eye = torch.diag(torch.ones(3, dtype=torch.float64), 1)
    for a in range(0, len(x), CHUNK):
        d = torch.as_tensor(x[a:a + CHUNK] - top[a:a + CHUNK])
        m = torch.diag_embed(d) + eye
        out[a:a + CHUNK] = 6.0 * torch.linalg.matrix_exp(m)[:, 0, 3].numpy()
    return np.exp(top[:, 0]) * out


def tet_sigma(tets: np.ndarray, vertex_log: np.ndarray, mode: str) -> np.ndarray:
    """[T] float64 sigma of each tet from the clamped per-vertex log density."""
    if mode not in MODES:
        raise ValueError(f"mode is one of {MODES}")
    corners = np.clip(np.asarray(vertex_log, np.float64), -vdensity.LOG_MAX, vdensity.LOG_MAX)[np.asarray(tets)]
    if mode == "centroid":
        return np.exp(corners.mean(axis=1))
    return volume_mean_exp(corners)


def raw_of_sigma(sigma: np.ndarray) -> np.ndarray:
    """softplus^-1 in float64 (y + log(-expm1(-y))), as float32."""
    y = np.maximum(np.asarray(sigma, np.float64), 1e-300)
    return (y + np.log(-np.expm1(-y))).astype(np.float32)


def bake(mesh_path: Path, model_path: Path, out: Path, mode: str = "volume") -> dict:
    params, meta = tetloop.load_model(model_path)
    if vdensity.layout(params) != "vertex":
        raise ValueError(f"{model_path} is not a per-vertex density model")
    mesh = tetmesh.load(mesh_path)
    if meta.get("mesh_sha256") != mesh.meta["sha256"]:
        raise ValueError(f"{model_path} was fitted on another mesh")
    vlog = np.asarray(params[vdensity.KEY], np.float64)
    if len(vlog) != len(mesh.vertices) or len(params["sh"]) != len(mesh.tets):
        raise ValueError("the model's arrays do not fit the mesh")
    sigma = tet_sigma(mesh.tets, vlog, mode)
    raw = raw_of_sigma(sigma)
    if not np.isfinite(raw).all():
        raise ValueError("the baked density is not finite")
    keep = {k: meta[k] for k in ("recipe", "iterations", "mesh_sha256") if k in meta}
    tetloop.save_model(out, {"density": raw, "sh": np.asarray(params["sh"], np.float32)},
                       dict(keep, baked={"mode": mode, "model": Path(model_path).name}))
    corners = np.clip(vlog, -vdensity.LOG_MAX, vdensity.LOG_MAX)[mesh.tets]
    spread = corners.max(axis=1) - corners.min(axis=1)
    q = (0.5, 0.9, 0.99, 1.0)
    return {"model": Path(model_path).name, "mode": mode, "tets": int(len(mesh.tets)),
            "vertices": int(len(mesh.vertices)),
            "spread": {str(p): float(np.quantile(spread, p)) for p in q},
            "log_sigma": {str(p): float(np.quantile(np.log(sigma), p)) for p in (0.01, 0.5, 0.99)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=MODES, default="volume")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"bake: {out} exists", file=sys.stderr)
        return 2
    try:
        summary = bake(Path(args.mesh), Path(args.model), out, args.mode)
    except (OSError, ValueError, KeyError) as e:
        print(f"bake: {e}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
