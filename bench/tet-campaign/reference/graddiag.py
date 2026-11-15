"""A diagnosis of gradcheck's classes: which param set (or class) and VARIANTS combination carry the
reference's own float32 error, and what the worst jobs' bad elements are like. First for lego (Book,
2026-11-14, after cal-f3's lego density_train.bad_fraction of 0.0159), then for the small cases' regular and
degenerate classes (after cal-f4's image findings there). Not a gate check; outside the measured set;
nothing is frozen, and no tolerance or class is changed by it.

    python3 -I graddiag.py --mesh LEGO.npz --train DIR --fitted MODEL.npz --out DIR [--seeds 2]
        [--replay CALIBRATION.json] [--by density_train.bad_fraction] [--device cuda]
    python3 -I graddiag.py --classes regular,degenerate --out DIR [--seeds 2] [--replay CALIBRATION.json]
        [--device cuda]

--classes picks the jobs: lego,fitted (the default: lego's three param sets, steps below) or any of
regular and degenerate (the small cases, which need no lego mesh, data or fitted model; a replay gives
the calibration's small cases whatever its fitted model, since write_cases draws them first). With the
small classes, step 3 instead picks, per class and image metric, the variant run and job with the
largest value, and the tables are per class rather than per set; each analysis's image section
(analyse_image) is the one that matters there.

Per seed (fresh, or with --replay the first --seeds of a gradcheck calibration's, measured on the same
fitted model: write_cases draws every case from the seed, so the lego jobs come out as that
calibration's did):
1. gradcheck's cases (write_cases, as the calibration writes them), of which only lego's jobs are run:
   per camera, two sampled param sets (a, b) and the fitted model plus noise (c);
2. the truth (gradchild, float64) and the reference in float32 for every VARIANTS combination, REPEATS
   times, and the early-termination probes, compared as the calibration compares them;
3. the variant run with the largest --by on any job; under it, each param set's job with the largest is
   rendered again (gradchild, that variant once), and its arrays kept;
4. graddiagchild.py renders those jobs again, in float64 as the truth does and in float32 as the variant
   does, and records per tet (segments, transmittance, optical depth, the flipped pixels it crosses) and
   per segment of every tet a bad element lies in;
5. analyse_job: per quantity, the bad elements (compare's rule) and their tets, against every visible
   tet.

<out>/diagnosis.json:
- "table": {set: {VARIANTS combination: {quantity: {metric: the largest over seeds, views and repeats}}}},
  sets named by SETS; "probes": the same per probe; "per_job": every seed's metrics, run by run;
- "analyses": per seed and set, the job analysed: its rerun's metrics, the image's residual against the
  target and where the L1 sign flips, the visible tets' properties, and per quantity (QUANTITIES):
  the bad elements' |b| and |a - b| over rms(b); their tets' properties (TET_PROPERTIES), against the
  visible tets'; how the bad elements cluster in tets and in the image (a GRID x GRID count of the pixels
  their tets' segments cross); at the segments of those tets, the float32 scan's and geometry's
  differences from float64, and for the training quantities the residual and flipped share; and the
  WORST_ROWS largest bad elements one by one; "worst": the analysis with the largest --by.
analyse_image, per job: the image's rms and |b|; at the bad pixels, |b| over rms, the error in float32
ulps of b, and per pixel whether the ray hits the mesh in each precision (a miss shows the background),
its segment count change, the clamp margin of its tets, and how near (in float32 ulps of the coordinates)
its ray runs along a face plane (graze) or passes an edge; each against every pixel's, with the
WORST_ROWS largest bad channels one by one; and with the jittered truth's spread (gradcheck.add_spread,
run after the truth so that every comparison is the gate's), the spread at the bad channels, how many
the excess rule still finds bad, and each worst channel's spread and error beyond EXCESS_K x it. The
image picks are by the raw metrics, so jobs the spread excuses are still analysed.
The three causes Book named for lego read off as: (a) a float32 scan over large optical depths: the bad tets deep
(optical_depth_before), the float32-scan variants worse than the float64 ones, a large scan difference
at their segments; (b) the training loss near the optimum: only the fitted set and the train
quantities, the bad tets crossing pixels whose L1 sign flips (residual below the float32 image error);
(c) face-plane ties: the segment geometry differing between the precisions at the bad tets (segments
present in one only, length differences). One more kink is recorded beside them, the colour clamp at 0:
clamp_margin, each tet's smallest |colour| before the clamp.

Exit status: 0 written, 1 failed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradcheck  # noqa: E402
import landlock  # noqa: E402
import refcommon  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec  # noqa: E402

SETS = {"a": "sampled-a", "b": "sampled-b", "c": "fitted"}
LEGO_CLASSES = ("lego", "fitted")
SMALL_CLASSES = ("regular", "degenerate")
EPS32 = float(np.finfo(np.float32).eps)
# A ray this many float32 ulps of the coordinates' scale from a face plane (or an edge) is one float32 and
# float64 may put on either side.
NEAR_PLANE_ULPS = 16
TRAIN = ("density_train", "sh_train")
GRADIENTS = ("density", "sh", "density_train", "sh_train")
# A tet whose least occluded entry sees less than this transmittance counts as occluded: the stop-1e-4 probe's.
OCCLUDED_BELOW = 1e-4
# A colour channel this close to the clamp at 0 is one float32 and float64 may clamp differently.
NEAR_CLAMP = 1e-5
GRID = 8
WORST_ROWS = 20
QUANTILES = {"min": 0.0, "p10": 0.1, "p50": 0.5, "p90": 0.9, "max": 1.0}
TET_PROPERTIES = ("max_transmittance", "optical_depth_before", "sigma", "density", "mean_segment_tau", "segments",
                  "min_segment_length", "length_change", "segment_count_change", "clamp_margin")
DEFAULT_BY = "density_train.bad_fraction"


def quantiles(x) -> dict:
    """{"n", "min", "p10", "p50", "p90", "max"} of the finite values of x."""
    x = np.asarray(x, np.float64).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), **{k: float(v) for k, v in zip(QUANTILES, np.quantile(x, list(QUANTILES.values())))}}


def combo(name: str) -> str:
    """A variant run's VARIANTS combination: its name without the repeat."""
    return name.rsplit("-r", 1)[0]


def diag_variants() -> list:
    """gradcheck's calibration variants and probes; not its faults."""
    return [v for v in gradcheck.calibration_variants() if v["kind"] in ("variant", "probe")]


# --- part 1: the per-set tables ---------------------------------------------------------------------------

def group(jid: str) -> str:
    """A job's row in the tables: lego's by param set (SETS), the small cases' by class."""
    case = jid.rsplit("-", 2)[0]
    return SETS[jid[-1]] if case == "lego" else gradcheck.case_class(case)


def tables(per_seed: list) -> tuple:
    """({group: {combination: {quantity: {metric: max}}}}, {group: {probe: ...}}) over seeds, views and repeats;
    per_seed is each seed's metrics {variant run: {job id: {quantity: metrics}}}."""
    table, probes = {}, {}
    for metrics in per_seed:
        for name, jobs in metrics.items():
            into, key = (probes, name) if name in gradcheck.PROBES else (table, combo(name))
            for jid, m in jobs.items():
                row = into.setdefault(group(jid), {}).setdefault(key, {})
                for q, qm in m.items():
                    if "error" in qm:
                        continue
                    for k in gradcheck.metrics_for(q) + (gradcheck.IMAGE_INFO if q == "image" else ()):
                        if k in qm:
                            row.setdefault(q, {})[k] = max(row.get(q, {}).get(k, 0.0), qm[k])
    return table, probes


def worst_jobs(metrics: dict, by: str) -> tuple:
    """(the variant run with the largest `by` on any job, its value, {set: that run's job with the largest `by`
    among the set's})."""
    q, k = by.split(".")
    best = None
    for name, jobs in metrics.items():
        if name in gradcheck.PROBES:
            continue
        for jid, m in sorted(jobs.items()):
            v = m.get(q, {}).get(k)
            if v is not None and (best is None or v > best[0]):
                best = (v, name)
    if best is None:
        raise ValueError(f"no lego job has {by}")
    picks = {}
    for jid, m in sorted(metrics[best[1]].items()):
        v = m.get(q, {}).get(k)
        if v is not None and (jid[-1] not in picks or v > metrics[best[1]][picks[jid[-1]]][q][k]):
            picks[jid[-1]] = jid
    return best[1], best[0], picks


def worst_image_jobs(metrics: dict, classes: tuple) -> list:
    """Per class and image metric, the variant run and job with the largest value (none where it is 0), by
    the raw metric (of |a - b|) where the truth had a spread, so that jobs the spread excuses are still
    analysed: [{"class", "metric", "variant", "job", "value", "excess"}]."""
    picks = []
    for cls in classes:
        for k in gradcheck.METRICS["image"]:
            best = None
            for name, jobs in sorted(metrics.items()):
                if name in gradcheck.PROBES:
                    continue
                for jid, m in sorted(jobs.items()):
                    image = m.get("image", {})
                    v = image.get(f"raw_{k}", image.get(k))
                    if group(jid) == cls and v and (best is None or v > best[0]):
                        best = (v, name, jid, image.get(k))
            if best is not None:
                picks.append({"class": cls, "metric": k, "variant": best[1], "job": best[2], "value": best[0],
                              "excess": best[3]})
    return picks


# --- part 2: one job's bad elements --------------------------------------------------------------------------

def bad_mask(a: np.ndarray, b: np.ndarray) -> tuple:
    """(gradcheck.compare's bad elements of a against the truth b, rms(b), each element's |a - b| over its
    allowance RTOL |b| + ATOL rms(b))."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    rms = float(np.linalg.norm(b)) / math.sqrt(max(b.size, 1))
    allowance = gradcheck.RTOL * np.abs(b) + gradcheck.ATOL * rms
    diff = np.abs(a - b)
    with np.errstate(divide="ignore", invalid="ignore"):
        excess = np.where(allowance > 0, diff / allowance, np.where(diff > 0, np.inf, 0.0))
    return diff > allowance, rms, excess


def element_tets(quantity: str, n_elements: int, n_tets: int) -> np.ndarray:
    """Each flattened element's tet: density [T], sh [T, 4, 3]."""
    per = n_elements // n_tets
    if per * n_tets != n_elements:
        raise ValueError(f"{quantity}: {n_elements} elements are not a whole number per tet of {n_tets}")
    return np.arange(n_elements) // per


def flipped(a_img: np.ndarray, b_img: np.ndarray, target: np.ndarray) -> np.ndarray:
    """[H, W, 3]: where sign(image - target), the L1 term's gradient, differs between the variant's image a
    and the truth's b."""
    t = target.astype(np.float64)
    return np.sign(a_img.astype(np.float64) - t) != np.sign(b_img.astype(np.float64) - t)


def per_pixel(flip: np.ndarray) -> np.ndarray:
    """[H * W]: each pixel's flipped channels."""
    return flip.reshape(-1, 3).sum(1).astype(np.int8)


def finite(x: float) -> float | None:
    return float(x) if math.isfinite(x) else None


def colour_before_clamp(sh: np.ndarray, centroids: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """[T, 3]: each tet's colour at its view direction (camera to centroid) before the clamp at 0, as
    tetref's sh_rgb computes it."""
    view = centroids.astype(np.float64) - origin
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    x, y, z = view[:, 0:1], view[:, 1:2], view[:, 2:3]
    return (spec.SH_C0 * sh[:, 0] - spec.SH_C1 * y * sh[:, 1] + spec.SH_C1 * z * sh[:, 2]
            - spec.SH_C1 * x * sh[:, 3] + 0.5)


def clamp_margins(params: dict, mesh, camera: dict) -> np.ndarray:
    """[T]: each tet's smallest |colour| before the clamp at 0, at this camera."""
    origin = np.linalg.inv(np.asarray(camera["w2c"], np.float64))[:3, 3]
    centroids = mesh.vertices.astype(np.float64)[mesh.tets].mean(1)
    return np.abs(colour_before_clamp(np.asarray(params["sh"], np.float64), centroids, origin)).min(1)


def tet_columns(raw: dict, density: np.ndarray, margin: np.ndarray) -> dict:
    """{TET_PROPERTIES: [T]} from the child's per-tet records (float64's unless named), the raw densities and
    the clamp margins."""
    count = raw["f64_count"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"max_transmittance": np.exp(raw["f64_max_log_t"]),
                "optical_depth_before": -raw["f64_max_log_t"],
                "sigma": spec.softplus(density.astype(np.float64)),
                "density": density.astype(np.float64),
                "mean_segment_tau": raw["f64_sum_tau"] / count,
                "segments": count,
                "min_segment_length": raw["f64_min_len"],
                "length_change": np.abs(raw["f32_sum_len"] - raw["f64_sum_len"]) / raw["f64_sum_len"],
                "segment_count_change": raw["f32_count"] - count,
                "clamp_margin": margin}


def tet_table(cols: dict, idx: np.ndarray, flips: np.ndarray | None) -> dict:
    """The properties of the tets idx: quantiles, and the shares occluded, near the clamp, clamped and (with
    the training loss's per-tet flipped channels) crossing a flipped pixel."""
    out = {p: quantiles(cols[p][idx]) for p in TET_PROPERTIES}
    n = max(len(idx), 1)
    out["tets"] = int(len(idx))
    out["occluded_share"] = float((cols["max_transmittance"][idx] < OCCLUDED_BELOW).sum() / n)
    out["near_clamp_share"] = float((cols["clamp_margin"][idx] < NEAR_CLAMP).sum() / n)
    if flips is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["flipped_channel_share"] = quantiles(flips[idx] / (3 * cols["segments"][idx]))
        out["crossing_a_flip_share"] = float((flips[idx] > 0).sum() / n)
    return out


def pixel_grid(pix: np.ndarray, width: int, height: int) -> list:
    """GRID x GRID counts of the distinct pixels pix (row-major), by image region."""
    pix = np.unique(pix)
    rows, cols = pix // width * GRID // height, pix % width * GRID // width
    grid = np.zeros((GRID, GRID), np.int64)
    np.add.at(grid, (rows, cols), 1)
    return grid.tolist()


def segment_table(raw: dict, tets: np.ndarray, n_tets: int, width: int, height: int, residual: np.ndarray | None,
                  flips: np.ndarray | None) -> dict:
    """At the segments of the tets `tets`: the float32 render's against float64's (matched by pixel and tet:
    a ray crosses a convex tet once), the pixels they cross, and for the training quantities the residual
    |truth - target| and the flipped share at those pixels' channels."""
    def pick(p):
        m = np.isin(raw[f"{p}_seg_tet"], tets)
        return {k: raw[f"{p}_seg_{k}"][m] for k in ("pix", "tet", "log_t", "tau", "len")}
    s64, s32 = pick("f64"), pick("f32")
    k64, k32 = s64["pix"] * n_tets + s64["tet"], s32["pix"] * n_tets + s32["tet"]
    both, i64, i32 = np.intersect1d(k64, k32, return_indices=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"segments_f64": int(len(k64)), "segments_f32": int(len(k32)), "matched": int(len(both)),
               "only_f64": int(len(k64) - len(both)), "only_f32": int(len(k32) - len(both)),
               "log_t_change": quantiles(np.abs(s32["log_t"][i32] - s64["log_t"][i64])),
               "length_change": quantiles(np.abs(s32["len"][i32] - s64["len"][i64]) / s64["len"][i64]),
               "tau": quantiles(s64["tau"]), "log_t": quantiles(s64["log_t"])}
    pix = np.union1d(s64["pix"], s32["pix"])
    out["pixels"] = int(len(pix))
    out["pixel_grid"] = pixel_grid(pix, width, height)
    if residual is not None:
        out["residual_at_pixels"] = quantiles(residual.reshape(-1, 3)[pix])
        out["flipped_channel_share_at_pixels"] = float(flips[pix].sum() / max(3 * len(pix), 1))
    return out


def analyse_job(truth: dict, got: dict, target: np.ndarray | None, params: dict, mesh, camera: dict,
                raw: dict) -> dict:
    """One job's analysis (the module docstring's part 5): truth and got are its float64 and float32 arrays,
    raw the child's records."""
    n_tets = len(mesh.tets)
    width, height = int(camera["width"]), int(camera["height"])
    cols = tet_columns(raw, np.asarray(params["density"]), clamp_margins(params, mesh, camera))
    visible = np.nonzero(raw["f64_count"] > 0)[0]
    out = {"rerun": gradcheck.compare_job(got, truth), "tets": n_tets, "visible_tets": tet_table(
        cols, visible, raw["f64_flips"] if target is not None else None)}
    for m in out["rerun"].values():
        m.pop("dtype", None)
    residual = flips = None
    if target is not None:
        residual = np.abs(truth["image"].astype(np.float64) - target.astype(np.float64))
        flip = flipped(got["image"], truth["image"], target)
        flips = per_pixel(flip)
        image_error = np.abs(got["image"].astype(np.float64) - truth["image"].astype(np.float64))
        out["image_residual"] = {"residual": quantiles(residual), "float32_error": quantiles(image_error),
                                 "flipped_channels": int(flip.sum()),
                                 "flipped_channel_share": float(flip.sum() / residual.size),
                                 "residual_at_flips": quantiles(residual[flip])}
    for q in gradcheck.QUANTITIES:
        if q not in truth:
            continue
        a, b = np.asarray(got[q]).ravel(), np.asarray(truth[q]).ravel()
        bad, rms, excess = bad_mask(a, b)
        idx = np.nonzero(bad)[0]
        row = {"elements": int(b.size), "bad": int(len(idx)), "bad_fraction": float(len(idx) / max(b.size, 1)),
               "rms": rms, "b_over_rms": {"bad": quantiles(np.abs(b[idx]) / rms if rms else []),
                                          "all": quantiles(np.abs(b) / rms if rms else [])},
               "error_over_rms": {"bad": quantiles(np.abs(a[idx] - b[idx]) / rms if rms else [])}}
        if q == "image":
            row["pixel_grid"] = pixel_grid(idx // 3, width, height)
            row["pixels"] = analyse_image(got[q], truth[q], raw, truth.get("image_spread"))
            out[q] = row
            continue
        tet_of_element = element_tets(q, b.size, n_tets)
        per_tet = np.bincount(tet_of_element[idx], minlength=n_tets)
        bad_tets = np.nonzero(per_tet)[0]
        counts = np.sort(per_tet[bad_tets])[::-1]
        half = int(np.searchsorted(np.cumsum(counts), counts.sum() / 2) + 1) if len(counts) else 0
        seen = bad_tets[raw["f64_count"][bad_tets] > 0]
        train = q in TRAIN and target is not None
        row["tets"] = {"bad": int(len(bad_tets)), "unseen_f64": int(len(bad_tets) - len(seen)),
                       "seen_f32_only": int(((raw["f64_count"][bad_tets] == 0) & (raw["f32_count"][bad_tets] > 0)).sum()),
                       "elements_per_tet": quantiles(counts), "top10_share": float(counts[:10].sum() / max(len(idx), 1)),
                       "tets_for_half": half}
        row["bad_tets"] = tet_table(cols, seen, raw["f64_flips"] if train else None)
        row["segments"] = segment_table(raw, bad_tets, n_tets, width, height, residual if train else None,
                                        flips if train else None)
        order = idx[np.argsort(-excess[idx], kind="stable")][:WORST_ROWS]
        rows = []
        for e in order:
            t = int(tet_of_element[e])
            r = {"element": int(e), "tet": t, "a": float(a[e]), "b": float(b[e]),
                 "b_over_rms": finite(abs(b[e]) / rms) if rms else None, "excess": finite(excess[e]),
                 **{p: finite(cols[p][t]) for p in TET_PROPERTIES}}
            if train:
                r["flipped_channels"] = float(raw["f64_flips"][t])
            rows.append(r)
        row["worst"] = rows
        out[q] = row
    return out


def analyse_image(a_img: np.ndarray, b_img: np.ndarray, raw: dict, spread: np.ndarray | None = None) -> dict:
    """The image's bad channels against the truth b, pixel by pixel (the module docstring's analyse_image);
    with the jittered truth's spread, how the excess rule treats them."""
    a, b = a_img.ravel(), b_img.ravel()
    bad, rms, excess = bad_mask(a, b)
    idx = np.nonzero(bad)[0]
    ulps = np.abs(a.astype(np.float64) - b) / np.spacing(np.abs(b).astype(np.float32)).astype(np.float64)
    c64, c32 = raw["f64_pix_count"], raw["f32_pix_count"]
    cols = {"hit_f64": c64 > 0, "hit_f32": c32 > 0, "count_change": c32 - c64, "sum_tau_f64": raw["f64_pix_sum_tau"],
            "clamp_margin": raw["f64_pix_margin"], "graze_ulps": raw["f64_pix_graze"] / EPS32,
            "edge_ulps": raw["f64_pix_edge"] / EPS32}

    def table(pix: np.ndarray) -> dict:
        n = max(len(pix), 1)
        hit = pix[cols["hit_f64"][pix]]
        return {"pixels": int(len(pix)), "miss_f64_share": float((~cols["hit_f64"][pix]).sum() / n),
                "hit_mismatch_share": float((cols["hit_f64"][pix] != cols["hit_f32"][pix]).sum() / n),
                "count_changed_share": float((cols["count_change"][pix] != 0).sum() / n),
                "count_change": quantiles(cols["count_change"][pix]),
                "near_clamp_share": float((cols["clamp_margin"][hit] < NEAR_CLAMP).sum() / max(len(hit), 1)),
                "near_plane_share": float((cols["graze_ulps"][hit] < NEAR_PLANE_ULPS).sum() / max(len(hit), 1)),
                "near_edge_share": float((cols["edge_ulps"][hit] < NEAR_PLANE_ULPS).sum() / max(len(hit), 1)),
                **{k: quantiles(cols[k][hit]) for k in ("sum_tau_f64", "clamp_margin", "graze_ulps", "edge_ulps")}}

    bad_pix = np.unique(idx // 3)
    width = a_img.shape[1]
    rows = []
    for e in idx[np.argsort(-excess[idx], kind="stable")][:WORST_ROWS]:
        px = int(e // 3)
        rows.append({"pixel": px, "row": px // width, "col": px % width, "channel": int(e % 3), "a": float(a[e]),
                     "b": float(b[e]), "excess": finite(excess[e]), "ulps": finite(ulps[e]),
                     **{k: (bool(v[px]) if v.dtype == bool else finite(v[px])) for k, v in cols.items()}})
    out = {}
    if spread is not None:
        spread = np.asarray(spread, np.float64).ravel()
        allowance = gradcheck.RTOL * np.abs(b) + gradcheck.ATOL * rms
        excess = np.maximum(0.0, np.abs(a.astype(np.float64) - b) - gradcheck.EXCESS_K * spread)
        still = idx[excess[idx] > allowance[idx]]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["spread"] = {"all": quantiles(spread), "at_bad": quantiles(spread[idx]),
                             "error_over_spread_at_bad": quantiles(np.abs(a[idx] - b[idx]) / spread[idx]),
                             "bad_by_excess": int(len(still)), "excused": int(len(idx) - len(still)),
                             "bites_share": float((gradcheck.EXCESS_K * spread > allowance).mean()),
                             "excess_max": float(excess.max()) if excess.size else 0.0,
                             "still_bad_pixels": np.unique(still // 3).tolist()[:WORST_ROWS]}
        for r in rows:
            e = r["pixel"] * 3 + r["channel"]
            r.update(spread=float(spread[e]), beyond_spread=float(excess[e]))
    return {**out, "rms": rms, "b": quantiles(np.abs(b)), "bad_channels": int(len(idx)),
            "b_over_rms_bad": quantiles(np.abs(b[idx]) / rms if rms else []),
            "error_bad": quantiles(np.abs(a[idx] - b[idx])), "ulps_bad": quantiles(ulps[idx]),
            "bad_pixels": table(bad_pix), "all_pixels": table(np.arange(len(c64))), "worst": rows}


def marks(truth: dict, got: dict, target: np.ndarray | None, n_tets: int, margin: np.ndarray) -> dict:
    """The child's marks for one job: the tets any gradient's bad elements lie in, the pixels with a bad
    image channel, the flipped channels, and the tets' clamp margins."""
    tets = set()
    for q in GRADIENTS:
        if q in truth:
            bad = bad_mask(np.asarray(got[q]).ravel(), np.asarray(truth[q]).ravel())[0]
            tets.update(element_tets(q, truth[q].size, n_tets)[np.nonzero(bad)[0]].tolist())
    flips = (per_pixel(flipped(got["image"], truth["image"], target)) if target is not None else
             np.zeros(truth["image"].shape[0] * truth["image"].shape[1], np.int8))
    bad_pixels = np.unique(np.nonzero(bad_mask(np.asarray(got["image"]).ravel(),
                                                np.asarray(truth["image"]).ravel())[0])[0] // 3)
    return {"bad_tets": np.array(sorted(tets), np.int64), "bad_pixels": bad_pixels.astype(np.int64), "flips": flips,
            "margin": np.asarray(margin, np.float64)}


# --- the run ----------------------------------------------------------------------------------------------

def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def replay_seeds(calibration: Path, fitted: Path | None, n: int) -> list:
    """The first n seeds of a calibration; with lego's classes (fitted given), only from one measured on the same
    fitted model, or its lego cases would not replay."""
    cal = json.loads(calibration.read_text())
    if fitted is not None and cal.get("fitted_sha256") != refcommon.file_sha256(fitted):
        raise ValueError(f"{calibration} was measured on fitted model {str(cal.get('fitted_sha256'))[:12]}, "
                         f"not {fitted}'s {refcommon.file_sha256(fitted)[:12]}: its cases would not replay")
    seeds = [s["seed"] for s in cal.get("seeds", [])]
    if len(seeds) < n:
        raise ValueError(f"{calibration} has {len(seeds)} seeds, not {n}")
    return seeds[:n]


def picks_of(metrics: dict, lego: bool, by: str) -> list:
    """The jobs to analyse: [{"variant", "job", and why: "set", "by_value", "variant_worst", "by_view" (lego) or
    "class", "metric", "value" (the small classes, one per class and image metric, a pair picked twice
    kept once with both reasons)}]."""
    if lego:
        q, k = by.split(".")
        name, value, sets = worst_jobs(metrics, by)
        by_view = {jid: m[q][k] for jid, m in metrics[name].items() if k in m.get(q, {})}
        return [{"variant": name, "job": jid, "set": SETS[s], "by_value": metrics[name][jid][q][k],
                 "variant_worst": value, "by_view": by_view} for s, jid in sorted(sets.items())]
    out = {}
    for p in worst_image_jobs(metrics, SMALL_CLASSES):
        row = out.setdefault((p["variant"], p["job"]), {"variant": p["variant"], "job": p["job"], "reasons": []})
        row["reasons"].append({k: p[k] for k in ("class", "metric", "value", "excess")})
    return list(out.values())


def diagnose(mesh: Path | None, train: Path | None, fitted: Path | None, out: Path, seeds: int = 2,
             replay: Path | None = None, by: str = DEFAULT_BY, device: str = "cuda", confine=landlock.confine,
             python: str = sys.executable, nvml=None, classes: tuple = LEGO_CLASSES) -> dict:
    classes = tuple(classes)
    lego = set(classes) <= set(LEGO_CLASSES)
    if not classes or not (lego or set(classes) <= set(SMALL_CLASSES)):
        raise ValueError(f"--classes is lego and fitted, or regular and degenerate, not {','.join(classes)}")
    q, k = by.split(".") if by.count(".") == 1 else (None, None)
    if q not in gradcheck.QUANTITIES or k not in gradcheck.metrics_for(q):
        raise ValueError(f"--by is quantity.metric of gradcheck's, not {by}")
    if out.exists():
        raise ValueError(f"{out} exists")
    if lego:
        if mesh is None or train is None or fitted is None:
            raise ValueError("lego's classes need --mesh, --train and --fitted")
        problem = gradcheck.lego_mesh_ok(mesh)
        if problem:
            raise ValueError(problem)
    seed_list = (replay_seeds(replay, fitted if lego else None, seeds) if replay is not None else
                 [int.from_bytes(os.urandom(8), "little") >> 1 for _ in range(seeds)])
    report = {"check": "gradcheck-diagnosis", "classes": list(classes), "by": by if lego else None, "sets": SETS,
              "rtol": gradcheck.RTOL, "atol": gradcheck.ATOL, "variants": gradcheck.VARIANTS,
              "repeats": gradcheck.REPEATS, "fitted_sha256": refcommon.file_sha256(fitted) if lego else None,
              "seeds": seed_list,
              "replay": ({"calibration": str(replay), "calibration_sha256": refcommon.file_sha256(replay)}
                         if replay is not None else None),
              "occluded_below": OCCLUDED_BELOW, "near_clamp": NEAR_CLAMP, "near_plane_ulps": NEAR_PLANE_ULPS,
              "children": [], "per_job": [], "analyses": []}
    out.mkdir(parents=True)
    nvml = nvml if nvml is not None else gradcheck.open_nvml(device)
    variants = diag_variants()

    def child(work: Path, name: str, spec_: dict, read: list, limit: float, script: str = "gradchild.py") -> None:
        run = gradcheck.run_child(dict(spec_, out=str(work / name)), read, work / name, work / f"{name}.log",
                                  device, limit, confine, python, nvml, script)
        report["children"][-1][name] = run
        problem = gradcheck.child_failure(name, run, work / f"{name}.log")
        if problem:
            raise RuntimeError(problem)

    for s, seed in enumerate(seed_list):
        work = out / f"seed-{s}"
        report["children"].append({"seed": seed})
        try:
            work.mkdir()
            inputs = work / "inputs"
            cases = gradcheck.write_cases(inputs, seed, mesh, train, False, fitted, small_only=not lego)
            if lego:  # the fitted set's jobs are their own class: lego's case, all three sets
                jobs = [j for j in cases["jobs"] if j["case"] == "lego"]
            else:
                jobs = [j for j in cases["jobs"] if j["class"] in classes]
            names = {j["case"] for j in jobs}
            only = dict(cases, jobs=jobs, cases=[c for c in cases["cases"] if c["name"] in names],
                        meshes={m: f for m, f in cases["meshes"].items() if m in {j["mesh"] for j in jobs}})
            (inputs / "cases.json").write_text(json.dumps(only) + "\n")
            base = {"inputs": str(inputs), "renderer": "tetref", "device": device}
            child(work, "truth", dict(base, dtype="float64",
                                      variants=[{"name": "truth", "chunk_rows": gradcheck.TRUTH_CHUNK_ROWS}]),
                  [inputs], gradcheck.TIME_LIMIT)
            run, problem = gradcheck.add_spread(work, jobs, device, confine, python, nvml)
            report["children"][-1]["jitter"] = run
            if problem:
                raise RuntimeError(problem)
            child(work, "variants", dict(base, dtype="float32", variants=variants, compare_to=str(work / "truth")),
                  [inputs, work / "truth"], gradcheck.CALIBRATION_LIMIT)
            results = json.loads((work / "variants" / "results.json").read_text())
            errors = [(v, j, r["error"]) for v, jobs_ in results.items() for j, r in jobs_.items() if r["error"]]
            if errors:
                raise RuntimeError(f"the reference failed: {errors[:3]}")
            metrics = json.loads((work / "variants" / "metrics.json").read_text())
            for jobs_ in metrics.values():
                for m in jobs_.values():
                    for qm in m.values():
                        qm.pop("dtype", None)
            report["per_job"].append(metrics)
            picks = picks_of(metrics, lego, by)
            if not picks:
                continue
            by_id = {j["id"]: j for j in jobs}
            rerun = sorted({p["variant"] for p in picks})
            picked = [j for j in jobs if j["id"] in {p["job"] for p in picks}]
            (inputs / "cases.json").write_text(json.dumps(dict(only, jobs=picked)) + "\n")
            child(work, "rerun", dict(base, dtype="float32", variants=[v for v in variants if v["name"] in rerun]),
                  [inputs], gradcheck.TIME_LIMIT)
            meshes = {m: tetmesh.load(inputs / f) for m, f in only["meshes"].items()}
            arrays, entries = {}, []
            (inputs / "marks").mkdir()
            for i, p in enumerate(picks):
                job, key = by_id[p["job"]], f"pick-{i}"
                truth = load_npz(work / "truth" / "truth" / f"{job['id']}.npz")
                got = load_npz(work / "rerun" / p["variant"] / f"{job['id']}.npz")
                target = np.load(inputs / job["target"]) if job["target"] else None
                params = load_npz(inputs / job["params"])
                mesh_ = meshes[job["mesh"]]
                np.savez(inputs / "marks" / f"{key}.npz",
                         **marks(truth, got, target, len(mesh_.tets), clamp_margins(params, mesh_, job["camera"])))
                entries.append(dict(job, id=key, marks=f"marks/{key}.npz",
                                    variant=next(v for v in variants if v["name"] == p["variant"])))
                arrays[key] = (truth, got, target, params, mesh_, job)
            child(work, "diag", {"inputs": str(inputs), "device": device,
                                 "truth_chunk_rows": gradcheck.TRUTH_CHUNK_ROWS,
                                 "jobs": sorted(entries, key=lambda e: e["mesh"])},
                  [inputs], gradcheck.TIME_LIMIT, "graddiagchild.py")
            for i, p in enumerate(picks):
                truth, got, target, params, mesh_, job = arrays[f"pick-{i}"]
                analysis = analyse_job(truth, got, target, params, mesh_, job["camera"],
                                       load_npz(work / "diag" / f"pick-{i}.npz"))
                report["analyses"].append({"seed": seed, "seed_index": s, "class": job["class"], **p, **analysis})
        finally:
            shutil.rmtree(work, ignore_errors=True)
    report["table"], report["probes"] = tables(report["per_job"])
    analyses = report["analyses"]
    if lego:
        report["worst"] = max(range(len(analyses)), key=lambda i: analyses[i]["by_value"], default=None)
    else:  # per class and image metric, the analysis with the largest value over the seeds
        best = {}
        for i, a in enumerate(analyses):
            for r in a["reasons"]:
                if (r["class"], r["metric"]) not in best or r["value"] > best[r["class"], r["metric"]][0]:
                    best[r["class"], r["metric"]] = (r["value"], i)
        report["worst"] = {}
        for (cls, metric), (_, i) in sorted(best.items()):
            report["worst"].setdefault(cls, {})[metric] = i
    (out / "diagnosis.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--classes", default=",".join(LEGO_CLASSES))
    ap.add_argument("--mesh")
    ap.add_argument("--train")
    ap.add_argument("--fitted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--replay")
    ap.add_argument("--by", default=DEFAULT_BY)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = ap.parse_args(argv)
    if not 1 <= args.seeds <= 10:
        ap.error("--seeds is 1 to 10")
    path = lambda v: Path(v) if v else None  # noqa: E731
    try:
        report = diagnose(path(args.mesh), path(args.train), path(args.fitted), Path(args.out), args.seeds,
                          path(args.replay), args.by, args.device, classes=tuple(args.classes.split(",")))
    except (ValueError, RuntimeError, OSError) as e:
        print(f"graddiag: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"seeds": report["seeds"], "worst": report["worst"], "table": report["table"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
