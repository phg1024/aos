"""The edge ball's gate (MEMO-edges.md; Book, 2026-11-24): fits on edgeball.py's scene, scored in errsplit's classes
on test, the fitted train views and the held-out ones. CPU only. Two kinds of run, each printing one JSON row:

    python3 -I edgegate.py base ROOT NAME SEED [--max-tets N] [--iterations N] [--size N] [--points N] [--until N]
    python3 -I edgegate.py layout ROOT BASE_RUN LAYOUT SEED [--iterations N] [--size N] [--color tet|vertex]
        [--distortion W] [--colour-term exact|const|mid] [--move-lr R] [--lap-weight L]

- base: fit.py's recipe as on lego (log density, jitter, error placement, held-out views edgeball.HOLD, refinement
  to max_tets, the torch trainer), the snapshot scored with score.py (split renders kept) and errsplit;
- layout: lindens.fit_frozen of one density layout (and colour layout, --color) from scratch on a base run's final
  mesh, scored by lindens; the row adds each part's edges split into rim and interior (lindens.edge_parts), and for
  the p2 layout lindens.p2_stats (whether the quadratic part is used).

Calibration (before any lever is gated; Book's criteria): base at the chosen size shows lego's signature: edges
at least 80% of test error, an edge train-to-held-out gap of at least 3 dB, and 1.25 times the tets within 0.2 dB on
test edges. The gate: a lever's mean change on test edges over 3 seeds at least +1 dB, held-out agreeing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

import edgeball  # noqa: E402
import errsplit  # noqa: E402

PARTS = (("test", "test"), ("train", "train"), ("heldout", "train"))


def row_of(classes_by_part: dict) -> dict:
    out = {}
    for part, res in classes_by_part.items():
        out[part] = {"psnr": round(res["psnr"], 3),
                     **{c: [round(res["classes"][c]["pixel_share"], 3), round(res["classes"][c]["error_share"], 3),
                            None if res["classes"][c]["psnr"] is None else round(res["classes"][c]["psnr"], 2)]
                        for c in errsplit.CLASSES}}
    return out


def base(root: Path, name: str, seed: int, size: int = 48, iterations: int = 6000, max_tets: int = 60000,
         points: int = 1000, until: int = 2000, every: int = 250) -> dict:
    import fit
    import score as scoremod
    sc = edgeball.write_scene(root, size)
    out = root / f"{name}-{seed}"
    refine = {"every": every, "until": until, "growth": 1.4, "score_views": 30, "max_tets": max_tets, "place": "error"}
    recipe = fit.merged({"size": size, "iterations": iterations, "points": points, "snapshots": [], "seed": seed,
                         "renderer": "torch", "jitter": True, "density_param": "log", "lr_sh1": 0.0005,
                         "holdout": edgeball.HOLD, "refine": refine, "crosscheck_every": 100000})
    t0 = time.time()
    fit.run(sc, out, recipe, "cpu")
    log = json.loads((out / "fit.json").read_text())
    snap = log["snapshots"][-1]
    s = scoremod.score(sc, out / snap["mesh"], out / snap["model"], out / "test.npz", train_views=None,
                       device="cpu", holdout=edgeball.HOLD, split_renders=out / "splits")
    parts = {}
    for part, path, split in (("test", out / "test.npz", "test"), ("train", out / "splits/train.npz", "train"),
                              ("heldout", out / "splits/heldout.npz", "train")):
        parts[part] = errsplit.run(sc, [path], out / f"errsplit-{part}", split_name=split)["renders"][path.name]
        parts[part]["psnr"] = s[part]["psnr"]  # score.py's float renders, not errsplit's uint8 copies
    return {"kind": "base", "arm": name, "seed": seed, "tets": snap["tets"], "seconds": round(time.time() - t0),
            **row_of(parts)}


def layout(root: Path, base_run: Path, layout_name: str, seed: int, iterations: int = 6000, size: int = 48,
           color: str = "tet", distortion: float = 0.0, colour_term: str = "exact", move_lr: float = 0.0,
           lap_weight: float = 0.0) -> dict:
    import lindens
    import tetmesh
    sc = edgeball.write_scene(root, size)
    log = json.loads((base_run / "fit.json").read_text())
    mesh = tetmesh.load(base_run / log["snapshots"][-1]["mesh"])
    t0 = time.time()
    r = lindens.fit_frozen(sc, mesh, layout_name, size, iterations, holdout=edgeball.HOLD, seed=seed, color=color,
                           distortion=distortion, colour_term=colour_term, move_lr=move_lr,
                           lap_weight=lap_weight)
    s = lindens.score(sc, r["prepared"], layout_name, r["logd"], r["sh"], size, holdout=edgeball.HOLD, color=color,
                      colour_term=colour_term)
    row = row_of(s)
    for part, res in s.items():
        row[part]["edge_parts"] = {k: [round(v["pixel_share"], 3), round(v["error_share"], 3),
                                       None if v["psnr"] is None else round(v["psnr"], 2)]
                                   for k, v in res["edge_parts"].items()}
    extra = {}
    if layout_name == "p2":
        extra["p2_stats"] = lindens.p2_stats(r["prepared"], r["logd"])
    if distortion > 0:
        d = r["distortion"]
        extra = {"distortion": distortion, "distortion_mean": {"first_100": sum(d[:100]) / max(len(d[:100]), 1),
                                                                "last_100": sum(d[-100:]) / max(len(d[-100:]), 1)}}
    if color == "vertex":
        extra["colour_term"] = colour_term
        extra["colour_rows_guarded"] = r["colour_rows_guarded"]
    if move_lr > 0:
        extra["moves"] = r["moves"]
    return {"kind": "layout", "layout": layout_name, "color": color, "mesh": base_run.name, "seed": seed,
            "tets": len(mesh.tets), "seconds": round(time.time() - t0), **extra, **row}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    b = sub.add_parser("base")
    b.add_argument("root")
    b.add_argument("name")
    b.add_argument("seed", type=int)
    b.add_argument("--max-tets", type=int, default=60000)
    b.add_argument("--iterations", type=int, default=6000)
    b.add_argument("--size", type=int, default=48)
    b.add_argument("--points", type=int, default=1000)
    b.add_argument("--until", type=int, default=2000)
    lay = sub.add_parser("layout")
    lay.add_argument("root")
    lay.add_argument("base_run")
    lay.add_argument("layout")
    lay.add_argument("seed", type=int)
    lay.add_argument("--iterations", type=int, default=6000)
    lay.add_argument("--size", type=int, default=48)
    lay.add_argument("--color", choices=("tet", "vertex"), default="tet")
    lay.add_argument("--distortion", type=float, default=0.0)
    lay.add_argument("--colour-term", choices=("exact", "const", "mid"), default="exact")
    lay.add_argument("--move-lr", type=float, default=0.0, help="vertex motion's rate, in mean edges a step")
    lay.add_argument("--lap-weight", type=float, default=0.0,
                     help="the displacement's Laplacian energy's weight in the loss (needs --move-lr)")
    args = ap.parse_args(argv)
    try:
        if args.kind == "base":
            row = base(Path(args.root), args.name, args.seed, args.size, args.iterations, args.max_tets, args.points,
                       args.until)
        else:
            row = layout(Path(args.root), Path(args.base_run), args.layout, args.seed, args.iterations, args.size,
                         args.color, args.distortion, args.colour_term, args.move_lr, args.lap_weight)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"edgegate: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
