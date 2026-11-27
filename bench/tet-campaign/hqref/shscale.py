"""A fitted model with its SH linear terms scaled (Book, 2026-11-26, after the rimcheck: does ficus's view-dependent
colour memorise?). The model's SH is degree 1, four coefficients a colour set: scale 0 is degree 0 (each colour
its DC term from every direction), scale 1 the model as fitted. Density, the DC terms, the mesh and the recipe
(its colour term with it) are kept bit for bit, so score.py and errsplit.py read the copy as they read the fit.

    python3 -I shscale.py --model MODEL.npz --scale 0 --out SCALED.npz

The meta gains "sh1_scale" and "scaled_from". Every colour layout (tet, corner, vertex) under either density
layout. OUT must not exist. Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import tetloop  # noqa: E402
import vdensity  # noqa: E402
from tetref import spec  # noqa: E402


def scaled(params: dict, meta: dict, scale: float, source: str = "") -> tuple:
    """(params with the colour layout's [:, 1:] times scale, meta with sh1_scale and scaled_from)."""
    if not (math.isfinite(scale) and scale >= 0.0):
        raise ValueError(f"scale must be finite and at least 0, not {scale}")
    key = spec.COLOR_KEYS[spec.color_kind(params)]
    out = {k: np.array(v, copy=True) for k, v in params.items()}
    sh = out[key]
    if sh.ndim < 3 or sh.shape[-2:] != (4, 3):
        raise ValueError(f"{key} is {sh.shape}: want degree-1 SH [..., 4, 3]")
    sh[..., 1:, :] = (sh[..., 1:, :].astype(np.float64) * scale).astype(sh.dtype)
    if "sh1_scale" in meta:
        raise ValueError("the model is already a scaled copy")
    return out, dict(meta, sh1_scale=float(scale), scaled_from=source)


def write(path: Path, params: dict, meta: dict) -> None:
    meta = {k: v for k, v in meta.items() if k not in ("format", "color", "density")}  # the savers set these
    if vdensity.layout(params) == "vertex":
        vdensity.save_model(path, params, meta)
    else:
        tetloop.save_model(path, params, meta)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        print(f"shscale: {out} exists", file=sys.stderr)
        return 2
    try:
        params, meta = tetloop.load_model(Path(args.model))
        params, meta = scaled(params, meta, args.scale, Path(args.model).name)
        write(out, params, meta)
    except (OSError, ValueError) as e:
        print(f"shscale: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"shscale: {out} (sh1_scale {args.scale})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
