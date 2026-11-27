"""Does a model's inside error grow with the camera gap, and does a truncated SH win on the far views? (Book,
2026-11-26, after Jobs A and B: ficus's inside falls 10 dB from train to test, and s = 1 is best on average.)
numpy only, no card, no photo: the scene's transforms files and errsplit.json files. Output goes under reports/.

    python3 -I insidegap.py --scene-dir DIR --out DIR --reference s1 \\
        --set s0 TEST_ERRSPLIT HELDOUT_ERRSPLIT --set s0.5 ... --set s1 ... [--set gsplat TEST_ERRSPLIT -]

Each --set is a name, a test errsplit.json and a held-out one ("-" for none). A file with more than one render
takes PATH::RENDER (the render's key, e.g. test-040000.npz). The gap is camgap.py's: the angle at the origin to
the nearest fitted camera (the train split less --holdout). Per group (test, held-out), the views sorted by gap and
cut in thirds; per third and set, the pooled inside and edges PSNR (errsplit's pooling) and the mean view PSNR.
Against --reference, per set: per third the inside PSNR difference (pooled) and the share of views whose inside MSE
is lower than the reference's, and over all views the correlation (Pearson, Spearman) of the gap with the per-view
inside PSNR difference. A set that wins on the far third while losing on average says view dependence
extrapolates badly; one that loses in every third says the colour is right where it is used. OUT/insidegap.json.
Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import camgap  # noqa: E402

FORMAT = "aos-ch13-hqref-insidegap-1"
HOLDOUT = list(range(5, 100, 10))  # fit.HOLDOUT
CLASSES = ("inside", "edges")


def load_render(spec: str) -> dict:
    """errsplit's result for one render: {"names", "per_view"}, from PATH or PATH::RENDER."""
    path, _, key = spec.partition("::")
    renders = json.loads(Path(path).read_text())["renders"]
    if key:
        if key not in renders:
            raise ValueError(f"{path}: no render {key} (has {sorted(renders)})")
        res = renders[key]
    elif len(renders) == 1:
        res = next(iter(renders.values()))
    else:
        raise ValueError(f"{path} has {len(renders)} renders: name one as PATH::RENDER ({sorted(renders)})")
    if len(res.get("names", [])) != len(res["per_view"]):
        raise ValueError(f"{spec}: per-view rows without their names")
    return {"names": list(res["names"]), "per_view": res["per_view"]}


def psnr(sse: float, pixels: int) -> float | None:
    """errsplit.psnr_of over a pooled class: sse is per-pixel channel-mean squared error summed."""
    if not pixels:
        return None
    mse = sse / pixels
    return float("inf") if mse <= 0 else -10.0 * math.log10(mse)


def view_rows(render: dict) -> dict:
    return {name: row for name, row in zip(render["names"], render["per_view"])}


def pooled(rows: list[dict]) -> dict:
    out = {c: psnr(sum(r[c]["sse"] for r in rows), sum(r[c]["pixels"] for r in rows)) for c in CLASSES}
    out["view_psnr"] = float(np.mean([r["psnr"] for r in rows]))
    return out


def inside_db(row: dict) -> float | None:
    return psnr(row["inside"]["sse"], row["inside"]["pixels"])


def analyse(names: list, gap: dict, sets: dict, reference: str) -> dict:
    """names: the group's views present in every set; gap: name -> degrees; sets: name -> {view: errsplit row}."""
    order = sorted(names, key=lambda n: (gap[n], n))
    thirds = [list(part) for part in np.array_split(np.array(order, dtype=object), 3) if len(part)]
    out = {"views": len(order), "thirds": [], "against_reference": {}}
    for part in thirds:
        g = [gap[n] for n in part]
        out["thirds"].append({"views": len(part), "gap_deg": camgap.quantiles(g),
                              "sets": {s: pooled([rows[n] for n in part]) for s, rows in sets.items()}})
    ref = sets[reference]
    for s, rows in sets.items():
        if s == reference:
            continue
        per_third = []
        for third, part in zip(out["thirds"], thirds):
            a, b = third["sets"][s]["inside"], third["sets"][reference]["inside"]
            have = [n for n in part if rows[n]["inside"]["pixels"]]
            wins = [rows[n]["inside"]["sse"] < ref[n]["inside"]["sse"] for n in have]
            per_third.append({"inside_db": None if a is None or b is None else a - b,
                              "edges_db": third["sets"][s]["edges"] - third["sets"][reference]["edges"]
                              if third["sets"][s]["edges"] is not None and third["sets"][reference]["edges"] is not None
                              else None,
                              "inside_win_share": float(np.mean(wins)) if wins else None})
        both = [n for n in order if rows[n]["inside"]["pixels"] and ref[n]["inside"]["pixels"]
                and math.isfinite(inside_db(rows[n])) and math.isfinite(inside_db(ref[n]))]
        d = [inside_db(rows[n]) - inside_db(ref[n]) for n in both]
        out["against_reference"][s] = {"by_third": per_third, "inside_views": len(both),
                                       "gap_vs_inside_db": camgap.correlation([gap[n] for n in both], d)}
    return out


def run(scene_dir: Path, sets: list, out: Path, reference: str, holdout=HOLDOUT) -> dict:
    """sets: [(name, test spec, held-out spec or None)]."""
    names = [s[0] for s in sets]
    if len(set(names)) != len(names) or reference not in names:
        raise ValueError(f"set names must be distinct and include the reference {reference!r}")
    train_names, train_c = camgap.centres(scene_dir, "train")
    held = sorted(set(holdout))
    if any(v >= len(train_names) for v in held):
        raise ValueError(f"holdout names views past the train split's {len(train_names)}")
    fitted = train_c[[i for i in range(len(train_names)) if i not in set(held)]]
    test_names, test_c = camgap.centres(scene_dir, "test")
    cams = {"test": (test_names, test_c), "heldout": ([train_names[i] for i in held], train_c[held])}
    report = {"format": FORMAT, "scene": Path(scene_dir).name, "reference": reference, "holdout": held,
              "sources": {s[0]: {"test": s[1], "heldout": s[2]} for s in sets}, "groups": {}}
    for group, column in (("test", 1), ("heldout", 2)):
        have = {s[0]: view_rows(load_render(s[column])) for s in sets if s[column] is not None}
        if reference not in have:
            continue
        cam_names, c = cams[group]
        g, _ = camgap.gaps(c, fitted)
        gap = {n: float(x) for n, x in zip(cam_names, g)}
        common = [n for n in cam_names if all(n in rows for rows in have.values())]
        if not common:
            raise ValueError(f"{group}: no view is in every set")
        report["groups"][group] = dict(analyse(common, gap, have, reference), sets=sorted(have))
    if not report["groups"]:
        raise ValueError("the reference has neither a test nor a held-out errsplit")
    out.mkdir(parents=True, exist_ok=True)
    (out / "insidegap.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--set", dest="sets", nargs=3, action="append", required=True,
                    metavar=("NAME", "TEST", "HELDOUT"))
    ap.add_argument("--holdout", default=",".join(str(v) for v in HOLDOUT))
    args = ap.parse_args(argv)
    try:
        holdout = [int(v) for v in args.holdout.split(",") if v]
    except ValueError:
        print("insidegap: --holdout is a comma list of train view indices", file=sys.stderr)
        return 2
    sets = [(n, None if t == "-" else t, None if h == "-" else h) for n, t, h in args.sets]
    try:
        rep = run(Path(args.scene_dir), sets, Path(args.out), args.reference, holdout)
    except (OSError, ValueError, KeyError) as e:
        print(f"insidegap: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    summary = {g: {s: [t["inside_db"] for t in v["by_third"]] for s, v in r["against_reference"].items()}
               for g, r in rep["groups"].items()}
    print(json.dumps({"inside_db_by_gap_third": summary}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
