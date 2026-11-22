"""Where a fit's first non-finite value came from, from fit.py's OUT/nonfinite.npz (Book, 2026-11-21). CPU only.

    <tet env>/bin/python -I nonfinite_repro.py --dump OUT/nonfinite.npz [--render] [--out REPORT.json]

- the planes (geomref.planes: unit normals, offsets, heights) recomputed from the dumped positions in float32, as
  the trainer computes them, and in float64: which tets have a non-finite value in either, and their geometry
  (volume, smallest height and face area against the mesh's medians);
- the params and their gradients: which tets hold a non-finite value;
- with --render: the dumped view rendered by the trainer's torch backend in float32 (the CUDA kernels' arithmetic,
  with the dumped jitter and background) and by geomref in float64 (pixel centres: it takes no jitter): the
  non-finite pixels in each (memory-hungry on a full lego mesh: tens of GB).
Prints one JSON line (and writes it to --out). Exit status: 0 written, 1 failed, 2 usage.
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

import refine  # noqa: E402
import tetmesh  # noqa: E402

LIST = 20  # tets listed by index


def face_areas(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """[T, 4]: the area of the face opposite each vertex."""
    p = np.asarray(vertices, np.float64)[tets]
    out = []
    for i in range(4):
        a, b, c = (p[:, j] for j in range(4) if j != i)
        out.append(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1))
    return np.stack(out, 1)


def geometry(vertices, tets, idx) -> list:
    vol = np.abs(tetmesh.signed_volumes(np.asarray(vertices, np.float64), tets))
    hmin = refine.tet_heights(np.asarray(vertices, np.float64), tets).min(axis=1)
    amin = face_areas(vertices, tets).min(axis=1)
    mv, mh, ma = np.median(vol), np.median(hmin), np.median(amin)
    return [{"tet": int(t), "volume_rel": float(vol[t] / mv), "height_rel": float(hmin[t] / mh),
             "area_rel": float(amin[t] / ma)} for t in idx[:LIST]]


def nonfinite_rows(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    return np.nonzero(~np.isfinite(a.reshape(len(a), -1)).all(axis=1))[0]


def analyse(dump: Path, render: bool = False) -> dict:
    import torch
    import geomref
    z = np.load(dump)
    v, tets = z["vertices"], z["tets"]
    out = {"iteration": int(z["iteration"]), "view": int(z["view"]), "tets": int(len(tets)),
           "vertices_nonfinite": int(len(nonfinite_rows(v)))}
    for name, dtype in (("float32", torch.float32), ("float64", torch.float64)):
        pl = geomref.planes(torch.as_tensor(v, dtype=dtype), tets)
        bad = np.unique(np.concatenate([nonfinite_rows(pl[k].numpy()) for k in ("normals", "offsets", "heights")]))
        out[f"planes_{name}"] = {"tets": int(len(bad)), "examples": geometry(v, tets, bad)}
    for key in z.files:
        if key.startswith(("param_", "grad_")):
            rows = nonfinite_rows(z[key])
            out[key] = {"rows": int(len(rows)), "first": rows[:LIST].tolist()}
    if render:
        import trainer
        cam = {"w2c": z["w2c"], "K": z["K"], "width": int(z["width"]), "height": int(z["height"])}
        if "jitter" in z.files:
            cam["jitter"] = torch.as_tensor(z["jitter"])
        params = {k[6:]: z[k] for k in z.files if k.startswith("param_")}
        import tetloop
        rp = tetloop.render_params({k: torch.as_tensor(x) for k, x in params.items()},
                                   "vertex" if "vertex_sh" in params else "tet")
        for name, dtype in (("trainer32", torch.float32), ("geomref64", torch.float64)):
            vt = torch.as_tensor(v, dtype=dtype)
            p = {k: x.to(dtype) for k, x in rp.items()}
            with torch.no_grad():
                img = (trainer.render_geom(vt, tets, p, cam, float(z["background"]), backend="torch")
                       if name == "trainer32" else geomref.render(vt, tets, p, dict(cam, jitter=None)))
            bad = ~torch.isfinite(img).all(dim=-1)
            out[f"render_{name}"] = {"nonfinite_pixels": int(bad.sum())}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        report = analyse(Path(args.dump), args.render)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"nonfinite_repro: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    text = json.dumps(report)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
