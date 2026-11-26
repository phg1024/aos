"""Where the test and held-out cameras sit against the fitted ones, and whether a snapshot-to-snapshot PSNR change
follows that (Book, 2026-11-25, on vden ficus: held-out rises from 10k to 40k while test falls). numpy only, no
card, no photo: the scene's transforms files and a study.json. Output goes under reports/, never into reference/ or
a round.

    python3 -I camgap.py --scene-dir DIR --study STUDY.json --out DIR [--from 10000] [--to 40000]

The cameras are blender.read_frames' (Blender's world, z up, the object at the origin). Per camera: its distance
from the origin, its elevation and azimuth, and its gap, the angle at the origin to the nearest fitted camera (the
train split less the study's holdout). Per group (fitted, held-out, test): those quantiles, the fitted group's gap
being to its nearest other fitted camera (the spacing a held-out camera's gap compares with). Per held-out and test
view, its PSNR at --from and --to from the study's per-view scores, and per group the change's mean (of per-view
PSNR, as score.py averages), its correlation (Pearson and Spearman) with the gap, the elevation, the distance and
the --from PSNR, and per third of the gap the change's mean and the mean PSNR at --from and at --to (the far
third's held-out PSNR is the held-out far-gap figure Book asked to report next to held-out). OUT/camgap.json.
Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))

import blender  # noqa: E402

FORMAT = "aos-ch13-hqref-camgap-1"
FEATURES = ("gap_deg", "elevation_deg", "distance", "psnr_from")


def centres(scene_dir: Path, split: str) -> tuple[list[str], np.ndarray]:
    """(names as score.py has them, e.g. "r_5"; [N, 3] camera centres) of a split."""
    _, frames = blender.read_frames(scene_dir, split)
    names = [Path(f["file_path"]).name for f in frames]
    return names, np.array([np.asarray(f["transform_matrix"], np.float64)[:3, 3] for f in frames])


def unit(c: np.ndarray) -> np.ndarray:
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def gaps(c: np.ndarray, fitted: np.ndarray, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(degrees to the nearest fitted camera, its index in fitted) for each camera of c, as seen from the origin."""
    cos = np.clip(unit(c) @ unit(fitted).T, -1.0, 1.0)
    if exclude_self:
        np.fill_diagonal(cos, -2.0)
    k = cos.argmax(axis=1)
    return np.degrees(np.arccos(np.clip(cos[np.arange(len(c)), k], -1.0, 1.0))), k


def geometry(c: np.ndarray) -> dict:
    r = np.linalg.norm(c, axis=1)
    return {"distance": r, "elevation_deg": np.degrees(np.arcsin(np.clip(c[:, 2] / r, -1.0, 1.0))),
            "azimuth_deg": np.degrees(np.arctan2(c[:, 1], c[:, 0]))}


def quantiles(x) -> dict:
    x = np.asarray(x, np.float64)
    return {"min": float(x.min()), "median": float(np.median(x)), "max": float(x.max())}


def ranks(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(np.float64)


def correlation(x, y) -> dict:
    """Pearson and Spearman of two equal-length samples; None where either is constant."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return {"pearson": None, "spearman": None}
    return {"pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": float(np.corrcoef(ranks(x), ranks(y))[0, 1])}


def snapshot(study: dict, iteration: int) -> dict:
    for snap in study["snapshots"]:
        if snap["iteration"] == iteration and snap.get("score") is not None:
            return snap["score"]
    raise ValueError(f"no scored snapshot at iteration {iteration}")


def per_view(score: dict, split: str) -> dict:
    s = score[split]
    return dict(zip(s["names"], s["psnr_per_view"]))


def change(rows: list[dict]) -> dict:
    d = np.array([r["psnr_to"] - r["psnr_from"] for r in rows])
    out = {"views": len(rows), "mean_db": float(d.mean()), "worse_share": float((d < 0).mean()),
           "correlation": {f: correlation([r[f] for r in rows], d) for f in FEATURES}}
    gap = np.array([r["gap_deg"] for r in rows])
    order = np.argsort(gap, kind="stable")
    p_from = np.array([r["psnr_from"] for r in rows])
    p_to = np.array([r["psnr_to"] for r in rows])
    out["by_gap_third"] = [{"gap_deg": quantiles(gap[part]), "views": len(part), "mean_db": float(d[part].mean()),
                            "psnr_from": float(p_from[part].mean()), "psnr_to": float(p_to[part].mean())}
                           for part in np.array_split(order, 3) if len(part)]
    return out


def run(scene_dir: Path, study: dict, out: Path, it_from: int, it_to: int) -> dict:
    holdout = set(study["plan"]["merged"]["holdout"])
    train_names, train_c = centres(scene_dir, "train")
    if any(v >= len(train_names) for v in holdout):
        raise ValueError(f"holdout names views past the train split's {len(train_names)}")
    fitted_idx = np.array([v for v in range(len(train_names)) if v not in holdout])
    held_idx = np.array(sorted(holdout), dtype=int)
    fitted = train_c[fitted_idx]
    test_names, test_c = centres(scene_dir, "test")
    a, b = snapshot(study, it_from), snapshot(study, it_to)
    report = {"format": FORMAT, "scene": study.get("scene"), "arm": study.get("arm"), "from": it_from, "to": it_to,
              "fitted_views": len(fitted_idx), "groups": {}, "change": {}, "per_view": {}}
    fg, _ = gaps(fitted, fitted, exclude_self=True)
    geo = geometry(fitted)
    report["groups"]["fitted"] = {"views": len(fitted), "gap_deg": quantiles(fg),
                                  **{k: quantiles(v) for k, v in geo.items() if k != "azimuth_deg"}}
    for group, names, c, split in (("heldout", [train_names[i] for i in held_idx], train_c[held_idx], "heldout"),
                                   ("test", test_names, test_c, "test")):
        g, k = gaps(c, fitted)
        geo = geometry(c)
        pa, pb = per_view(a, split), per_view(b, split)
        rows = []
        for i, name in enumerate(names):
            if name not in pa or name not in pb:
                continue
            rows.append({"name": name, "gap_deg": float(g[i]), "nearest": train_names[fitted_idx[k[i]]],
                         **{f: float(v[i]) for f, v in geo.items()}, "psnr_from": float(pa[name]),
                         "psnr_to": float(pb[name])})
        if not rows:
            raise ValueError(f"{group}: no view of the split has scores at both iterations")
        report["groups"][group] = {"views": len(rows), "gap_deg": quantiles([r["gap_deg"] for r in rows]),
                                   **{f: quantiles([r[f] for r in rows]) for f in ("distance", "elevation_deg")}}
        report["change"][group] = change(rows)
        report["per_view"][group] = rows
    out.mkdir(parents=True, exist_ok=True)
    (out / "camgap.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--study", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="it_from", type=int, default=10000)
    ap.add_argument("--to", dest="it_to", type=int, default=40000)
    args = ap.parse_args(argv)
    try:
        study = json.loads(Path(args.study).read_text())
        rep = run(Path(args.scene_dir), study, Path(args.out), args.it_from, args.it_to)
    except (OSError, ValueError, KeyError) as e:
        print(f"camgap: {e}", file=sys.stderr)
        return 1
    print(json.dumps({g: {"mean_db": c["mean_db"], "gap_deg": c["correlation"]["gap_deg"]}
                      for g, c in rep["change"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
