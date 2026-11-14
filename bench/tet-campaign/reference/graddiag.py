"""A diagnosis of gradcheck's lego class (Book, 2026-11-14, after cal-f3's finding that the reference's own
float32 density_train.bad_fraction reached 0.0159 on lego): which param set and VARIANTS combination carry
the error, and what the worst jobs' bad elements are like. Not a gate check; outside the measured set;
nothing is frozen, and no tolerance or class is changed by it.

    python3 -I graddiag.py --mesh LEGO.npz --train DIR --fitted MODEL.npz --out DIR [--seeds 2]
        [--replay CALIBRATION.json] [--by density_train.bad_fraction] [--device cuda]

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
The three causes Book named read off as: (a) a float32 scan over large optical depths: the bad tets deep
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

def tables(per_seed: list) -> tuple:
    """({set: {combination: {quantity: {metric: max}}}}, {set: {probe: ...}}) over seeds, views and repeats;
    per_seed is each seed's metrics {variant run: {job id: {quantity: metrics}}}."""
    table, probes = {}, {}
    for metrics in per_seed:
        for name, jobs in metrics.items():
            into, key = (probes, name) if name in gradcheck.PROBES else (table, combo(name))
            for jid, m in jobs.items():
                row = into.setdefault(SETS[jid[-1]], {}).setdefault(key, {})
                for q, qm in m.items():
                    if "error" in qm:
                        continue
                    for k in gradcheck.metrics_for(q):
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
    w2c = np.asarray(camera["w2c"], np.float64)
    origin = np.linalg.inv(w2c)[:3, 3]
    centroids = mesh.vertices.astype(np.float64)[mesh.tets].mean(1)
    margin = np.abs(colour_before_clamp(np.asarray(params["sh"], np.float64), centroids, origin)).min(1)
    cols = tet_columns(raw, np.asarray(params["density"]), margin)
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


def marks(truth: dict, got: dict, target: np.ndarray | None, n_tets: int) -> dict:
    """The child's marks for one job: the tets any gradient's bad elements lie in, and the flipped channels."""
    tets = set()
    for q in GRADIENTS:
        if q in truth:
            bad = bad_mask(np.asarray(got[q]).ravel(), np.asarray(truth[q]).ravel())[0]
            tets.update(element_tets(q, truth[q].size, n_tets)[np.nonzero(bad)[0]].tolist())
    flips = (per_pixel(flipped(got["image"], truth["image"], target)) if target is not None else
             np.zeros(truth["image"].shape[0] * truth["image"].shape[1], np.int8))
    return {"bad_tets": np.array(sorted(tets), np.int64), "flips": flips}


# --- the run ----------------------------------------------------------------------------------------------

def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def replay_seeds(calibration: Path, fitted: Path, n: int) -> list:
    cal = json.loads(calibration.read_text())
    if cal.get("fitted_sha256") != refcommon.file_sha256(fitted):
        raise ValueError(f"{calibration} was measured on fitted model {str(cal.get('fitted_sha256'))[:12]}, "
                         f"not {fitted}'s {refcommon.file_sha256(fitted)[:12]}: its cases would not replay")
    seeds = [s["seed"] for s in cal.get("seeds", [])]
    if len(seeds) < n:
        raise ValueError(f"{calibration} has {len(seeds)} seeds, not {n}")
    return seeds[:n]


def diagnose(mesh: Path, train: Path, fitted: Path, out: Path, seeds: int = 2, replay: Path | None = None,
             by: str = DEFAULT_BY, device: str = "cuda", confine=landlock.confine, python: str = sys.executable,
             nvml=None) -> dict:
    q, k = by.split(".") if by.count(".") == 1 else (None, None)
    if q not in gradcheck.QUANTITIES or k not in gradcheck.metrics_for(q):
        raise ValueError(f"--by is quantity.metric of gradcheck's, not {by}")
    if out.exists():
        raise ValueError(f"{out} exists")
    problem = gradcheck.lego_mesh_ok(mesh)
    if problem:
        raise ValueError(problem)
    seed_list = (replay_seeds(replay, fitted, seeds) if replay is not None else
                 [int.from_bytes(os.urandom(8), "little") >> 1 for _ in range(seeds)])
    report = {"check": "gradcheck-lego-diagnosis", "by": by, "sets": SETS, "rtol": gradcheck.RTOL,
              "atol": gradcheck.ATOL, "variants": gradcheck.VARIANTS, "repeats": gradcheck.REPEATS,
              "fitted_sha256": refcommon.file_sha256(fitted), "seeds": seed_list,
              "replay": ({"calibration": str(replay), "calibration_sha256": refcommon.file_sha256(replay)}
                         if replay is not None else None),
              "occluded_below": OCCLUDED_BELOW, "near_clamp": NEAR_CLAMP, "children": [], "per_job": [],
              "analyses": []}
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
            cases = gradcheck.write_cases(inputs, seed, mesh, train, False, fitted)
            lego = [j for j in cases["jobs"] if j["case"] == "lego"]  # the fitted set's jobs are their own class
            only = dict(cases, jobs=lego, cases=[c for c in cases["cases"] if c["name"] == "lego"],
                        meshes={"lego": cases["meshes"]["lego"]})
            (inputs / "cases.json").write_text(json.dumps(only) + "\n")
            base = {"inputs": str(inputs), "renderer": "tetref", "device": device}
            child(work, "truth", dict(base, dtype="float64",
                                      variants=[{"name": "truth", "chunk_rows": gradcheck.TRUTH_CHUNK_ROWS}]),
                  [inputs], gradcheck.TIME_LIMIT)
            child(work, "variants", dict(base, dtype="float32", variants=variants, compare_to=str(work / "truth")),
                  [inputs, work / "truth"], gradcheck.CALIBRATION_LIMIT)
            results = json.loads((work / "variants" / "results.json").read_text())
            errors = [(v, j, r["error"]) for v, jobs in results.items() for j, r in jobs.items() if r["error"]]
            if errors:
                raise RuntimeError(f"the reference failed: {errors[:3]}")
            metrics = json.loads((work / "variants" / "metrics.json").read_text())
            for jobs in metrics.values():
                for m in jobs.values():
                    for qm in m.values():
                        qm.pop("dtype", None)
            report["per_job"].append(metrics)
            name, value, picks = worst_jobs(metrics, by)
            variant = next(v for v in variants if v["name"] == name)
            picked = [j for j in lego if j["id"] in picks.values()]
            (inputs / "cases.json").write_text(json.dumps(dict(only, jobs=picked)) + "\n")
            child(work, "rerun", dict(base, dtype="float32", variants=[variant]), [inputs], gradcheck.TIME_LIMIT)
            lego_mesh = tetmesh.load(inputs / "meshes" / "lego.npz")
            arrays = {}
            (inputs / "marks").mkdir()
            for job in picked:
                truth = load_npz(work / "truth" / "truth" / f"{job['id']}.npz")
                got = load_npz(work / "rerun" / name / f"{job['id']}.npz")
                target = np.load(inputs / job["target"]) if job["target"] else None
                np.savez(inputs / "marks" / f"{job['id']}.npz", **marks(truth, got, target, len(lego_mesh.tets)))
                job["marks"] = f"marks/{job['id']}.npz"
                arrays[job["id"]] = (truth, got, target)
            child(work, "diag", {"inputs": str(inputs), "device": device, "mesh": "meshes/lego.npz",
                                 "truth_chunk_rows": gradcheck.TRUTH_CHUNK_ROWS, "variant": variant, "jobs": picked},
                  [inputs], gradcheck.TIME_LIMIT, "graddiagchild.py")
            for job in picked:
                truth, got, target = arrays[job["id"]]
                analysis = analyse_job(truth, got, target, load_npz(inputs / job["params"]), lego_mesh, job["camera"],
                                       load_npz(work / "diag" / f"{job['id']}.npz"))
                report["analyses"].append({
                    "seed": seed, "seed_index": s, "variant": name, "variant_worst": value, "job": job["id"],
                    "set": SETS[job["id"][-1]], "by_value": metrics[name][job["id"]][q][k],
                    "by_view": {jid: m[q][k] for jid, m in metrics[name].items() if k in m.get(q, {})},
                    **analysis})
        finally:
            shutil.rmtree(work, ignore_errors=True)
    report["table"], report["probes"] = tables(report["per_job"])
    report["worst"] = max(range(len(report["analyses"])), key=lambda i: report["analyses"][i]["by_value"],
                          default=None)
    (out / "diagnosis.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--fitted", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--replay")
    ap.add_argument("--by", default=DEFAULT_BY)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = ap.parse_args(argv)
    if not 1 <= args.seeds <= 10:
        ap.error("--seeds is 1 to 10")
    try:
        report = diagnose(Path(args.mesh), Path(args.train), Path(args.fitted), Path(args.out), args.seeds,
                          Path(args.replay) if args.replay else None, args.by, args.device)
    except (ValueError, RuntimeError, OSError) as e:
        print(f"graddiag: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"seeds": report["seeds"], "worst": report["worst"], "table": report["table"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
