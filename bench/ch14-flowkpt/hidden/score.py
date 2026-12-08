"""Scores a candidate's predictions against the hidden labels. Trusted code: it never runs the candidate.

    python3 -I score.py --predictions OUT --labels LABELS --out SCORES.json [--gate]

OUT/<set>.npy holds the candidate's float (N, 68, 2) landmarks in crop pixels, in the order of
INPUTS/<set>.keys.json (testsets.py). For each set in LABELS, score.py:
- maps them through the inverse crop to the original image's pixels;
- computes NME by the outer eye corners there (flowkpt.metrics), with the failure rate above 0.08 and AUC;
- reports the per-set numbers and the unions (300-W test and private).

**With --gate**, it also reports the gate scalar:

    gate = ( NME(300w/test) + mean(NME(300vw/category1), NME(300vw/category2), NME(300vw/category3)) ) / 2

The failure rate and AUC are reported but not gated.

A prediction file that is missing, has the wrong shape, or holds a non-finite value makes the whole
score invalid ("valid": false, with the reason). It is never silently dropped or clipped. Exit status:
0 valid, 1 invalid, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
START = os.path.normpath(os.path.join(HERE, "..", "start"))
if START not in sys.path:
    sys.path.insert(0, START)

from flowkpt import geometry, metrics, splits  # noqa: E402

VW_CATEGORIES = ("300vw/category1", "300vw/category2", "300vw/category3")


def gate_scalar(sets: dict) -> float:
    missing = [s for s in ("300w/test",) + VW_CATEGORIES if s not in sets]
    if missing:
        raise ValueError(f"the gate needs {missing}")
    vw = float(np.mean([sets[c]["nme"] for c in VW_CATEGORIES]))
    return (sets["300w/test"]["nme"] + vw) / 2


def item_nme(pred: np.ndarray, lab) -> np.ndarray:
    """Each item's NME: pred, (N, 68, 2) in crop pixels, mapped through the inverse crop of lab (a set's
    labels .npz) to the original image's pixels, against lab["orig"]."""
    size = int(lab["image_size"])
    pred = np.asarray(pred, dtype=np.float64)
    img = np.stack([geometry.from_crop(pred[i], lab["box"][i], size) for i in range(len(pred))])
    return metrics.nme(img, lab["orig"])


def score(predictions: str, labels: str, gate: bool = False, threshold: float = 0.08) -> dict:
    values, names, problems = [], [], []
    with open(os.path.join(labels, "inputs.json")) as f:
        info = json.load(f)
    for name in sorted(info["sets"]):
        f = name.replace("/", "__")
        lab = np.load(os.path.join(labels, f + ".npz"))
        n = len(lab["keys"])
        path = os.path.join(predictions, f + ".npy")
        if not os.path.exists(path):
            problems.append(f"{name}: no predictions")
            continue
        try:
            pred = np.load(path, allow_pickle=False)
        except ValueError as e:
            problems.append(f"{name}: unreadable: {e}")
            continue
        if pred.shape != (n, 68, 2):
            problems.append(f"{name}: predictions {pred.shape}, expected {(n, 68, 2)}")
            continue
        pred = pred.astype(np.float64)
        if not np.isfinite(pred).all():
            problems.append(f"{name}: non-finite predictions")
            continue
        values.extend(item_nme(pred, lab).tolist())
        names.extend([name] * n)
    out = {"format": "aos-ch14-scores-1", "valid": not problems, "problems": problems,
           "labels_manifest_sha256": info.get("manifest_sha256")}
    if problems:
        return out
    out["sets"] = metrics.by_set(values, names, threshold)
    if gate:
        out["gate"] = gate_scalar(out["sets"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gate", action="store_true")
    a = ap.parse_args(argv)
    res = score(a.predictions, a.labels, a.gate)
    splits.write_json(a.out, res)
    print(json.dumps({"out": a.out, "valid": res["valid"]}))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
