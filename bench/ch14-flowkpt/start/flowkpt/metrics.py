"""The standard landmark metric: NME by inter-ocular distance, failure rate and AUC.

For 68 points, the inter-ocular distance is between the outer eye corners, points 37 and 46 counting from 1
(indices 36 and 45). An item's NME is the mean point-to-point error over its 68 points divided by that
distance, computed in the original image's pixels. A failure is an item with NME above the threshold
(0.08). AUC is the area under the cumulative error curve up to the threshold, divided by the threshold;
for a finite set that is the mean of max(0, 1 - NME / threshold).

Sets are reported one by one, and as unions (UNIONS):
- "300w/test" is common plus challenging. Here "common" is LFPW's 224 test images, not the field's 554,
  since HELEN's test membership is not in the data we have (see splits.py).
- "300w/private" is the indoor/outdoor set.
Each 300-VW category is reported as a set.
"""

from __future__ import annotations

import numpy as np

LEFT_OUTER, RIGHT_OUTER = 36, 45
UNIONS = {
    "300w/test": ("300w/common", "300w/challenging"),
    "300w/private": ("300w/private_indoor", "300w/private_outdoor"),
}


def inter_ocular(gt: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt, dtype=np.float64)
    if gt.ndim != 3 or gt.shape[1] != 68 or gt.shape[2] != 2:
        raise ValueError(f"expected (N, 68, 2) landmarks, got {gt.shape}")
    d = np.linalg.norm(gt[:, LEFT_OUTER] - gt[:, RIGHT_OUTER], axis=1)
    if np.any(d <= 0):
        raise ValueError("an item has zero inter-ocular distance")
    return d


def nme(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-item NME, (N,)."""
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"prediction {pred.shape} and ground truth {gt.shape} differ")
    err = np.linalg.norm(pred - gt, axis=2).mean(axis=1)
    return err / inter_ocular(gt)


def summarize(values, threshold: float = 0.08) -> dict:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "nme": float(v.mean()), "failure_rate": float((v > threshold).mean()),
            "auc": float(np.clip(1.0 - v / threshold, 0.0, None).mean())}


def by_set(values, sets, threshold: float = 0.08) -> dict:
    """{set: summary} for each set present, each union whose parts are all present, and "all"."""
    values = np.asarray(values, dtype=np.float64)
    sets = np.asarray(sets)
    out = {s: summarize(values[sets == s], threshold) for s in sorted(set(sets.tolist()))}
    for union, parts in UNIONS.items():
        if all(p in out for p in parts):
            out[union] = summarize(values[np.isin(sets, parts)], threshold)
    out["all"] = summarize(values, threshold)
    return out
