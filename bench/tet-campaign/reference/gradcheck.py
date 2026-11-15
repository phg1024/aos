"""Gate check `gradcheck`: a candidate's images and gradients against the reference's, on small meshes and
on the real lego mesh.

    python3 -I gradcheck.py --candidate DIR --build DIR --scene lego --frozen DIR --train DIR
        [--quick] [--seed N] [--device cuda] [--report OUT.json]
    python3 -I gradcheck.py --calibrate --mesh LEGO.npz --train DIR --out DIR [--seeds 10]
        [--fitted MODEL.npz] [--device cuda]

The parent imports neither torch nor the candidate. Per invocation it draws a fresh seed (os.urandom;
--seed replays a recorded one and is refused with --report, the gate's form), writes the cases into
a new directory (cases()), and runs gradchild.py three times, each confined (landlock.py: the card, the
inputs, this directory; the candidate's child also its build, verified first with build.verify) and
each watched by memcap at 8,000 MiB with a TIME_LIMIT:
1. the candidate, in float32;
2. the truth: tetref in float64, at TRUTH_CHUNK_ROWS rows a band (the image does not depend on it);
3. the jittered truth (add_spread): the truth's images again (gradchild's forward mode), each camera's
   principal point moved by JITTER_ULPS float32 ulps of angle, +-x and +-y; each pixel channel's
   spread is the largest |jittered - truth| of the four.
The candidate's child exits before the truths are computed, and never reads them. The parent compares
the arrays (compare_job) and deletes them, whatever happens.

The cases, fresh each invocation:
- small uniform meshes (40, 400 and 4,000 points) seen by ring cameras at distance 4; a close camera
  just outside a face of the cube; a camera whose centre pixel's ray passes through a mesh vertex, and
  one whose centre ray lies in a face's plane; one mesh optically thin everywhere (B's series branch)
  and one nearly opaque;
- the frozen lego mesh at 400 x 400: two train views, whose jobs also carry the training loss against
  the view's image, and one random pose on the cameras' sphere (--quick: one train view).
Each camera is rendered twice, in one child, with two parameter sets (so a result cached across a change
of params is caught), and with --fitted / frozen-models/lego.npz (refcommon.frozen_model), a third for lego: the reference's
fitted model plus noise, whose jobs are a class of their own ("fitted"). Densities come from a target optical depth per tet, log-uniform over
[1e-3, 10] (sample_params); the SH colours reach the clamp at 0.
Each job's gradients are of a random linear functional, sum(cotangent * image), cotangent ~ N(0, 1).

Per job and quantity (image; density and sh, the linear functional's gradients; density_train and
sh_train, the training loss's), against the truth, with its class's tolerances (CLASSES), on the
metrics its class is judged on (JUDGED; every metric is reported): rel_l2 = |a - b| / |b|; max_abs (the image only);
bad_fraction, the share of elements with |a - b| > RTOL |b| + ATOL rms(b). The image's are of the excess
over its spread, max(0, |a - b| - EXCESS_K spread), in place of |a - b| (see EXCESS_K). Each must be at most its
frozen tolerance (<frozen>/freeze.json, "gradcheck"). Also: every output present, of the right shape,
float32 and finite, and the inputs unchanged by the call.

--calibrate measures the tolerances from the reference alone, never from a candidate: per seed, the
truth, then the reference in float32 for every VARIANTS combination, REPEATS times, and two probes and
four faults that do not enter the tolerances. A tolerance is min(MARGIN x the largest value seen,
CEILINGS, or a class's own in CLASS_CEILINGS); bad_fraction has a floor. It writes <out>/calibration.json for review: the maxima, the
proposed tolerances, whether each early-termination probe passes them, each fault's separation (the
best metric's value over its tolerance, at least FAULT_SEPARATION), and findings (a reference
maximum above a ceiling on a judged metric), each per tolerance class (CLASSES: the regular small cases,
the degenerate ones, lego's sampled sets, lego's fitted set). Nothing is frozen by this script.

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import blender  # noqa: E402
import landlock  # noqa: E402
import refcommon  # noqa: E402
import tetmesh  # noqa: E402

HERE = Path(__file__).resolve().parent
RTOL, ATOL = 1e-3, 1e-4
QUANTITIES = ("image", "density", "sh", "density_train", "sh_train")
METRICS = {"image": ("rel_l2", "max_abs", "bad_fraction")}
GRADIENT_METRICS = ("rel_l2", "bad_fraction")
MARGIN = 4.0
BAD_FRACTION_FLOOR = 1e-4
# Tolerance classes, calibrated apart: a ray along a face or through a vertex is a tie that float32 and
# float64 may break differently (h3 diagnosis: a face-plane ray moved 0.027 of length between the face's
# two tets), and one pooled maximum would let those cases loosen the rest.
# The fitted class (Book, from the gd-f3 diagnosis): lego's third param set, the fitted model plus noise,
# is a reference near its optimum, unlike the sampled sets, and the float32 reference's error there is of
# another kind (see JUDGED); pooled with lego's sampled sets, it lifted their tolerances past what
# stop-1e-4 reaches.
CLASSES = ("regular", "degenerate", "lego", "fitted")
CASE_CLASS = {"vertex-400": "degenerate", "face-400": "degenerate", "lego": "lego"}
FITTED_CLASS = "fitted"
# Fixed beside the measured tolerances (Book, 2026-11-13): a tolerance never exceeds these, and a
# reference maximum above one is a finding. The degenerate class has its own (Book, from gc-cal-1's
# per-job maxima, about an order above them), and none on the gradients' rel_l2, which it reports
# but does not judge (JUDGED).
CEILINGS = {"image": {"rel_l2": 1e-3, "max_abs": 1e-2, "bad_fraction": 1e-2},
            "gradient": {"rel_l2": 1e-2, "bad_fraction": 1e-2}}
# The fitted class's gradient bad_fraction ceiling is 0.02, so that its tolerance is MARGIN x gd-f3's 4.0e-3
# (the linear functional's float32 accumulation on small elements), not capped at 2.5x; the rest are CEILINGS.
# The degenerate class's image bad_fraction ceiling is 1e-2 (about 10 of a 33 x 33 view's pixels), its
# image judged by bad_fraction alone since gd-f4b (JUDGED).
CLASS_CEILINGS = {"degenerate": {"image": {"bad_fraction": 1e-2}, "gradient": {"bad_fraction": 1e-2}},
                  "fitted": {"image": CEILINGS["image"], "gradient": {"rel_l2": 1e-2, "bad_fraction": 2e-2}}}
CEILED = ("regular", "degenerate", "lego", "fitted")
# Reported job by job in the calibration, beside the class maxima: every class, so that any finding can be
# attributed to its job (Book, after cal-f4's regular and degenerate image findings).
PER_JOB_CLASSES = CLASSES
FAULT_SEPARATION = 10.0
VARIANTS = {"sort": ("key", "two"), "scan": ("float64", "float32"), "chunk_rows": (32, 64)}
REPEATS = 3
PROBES = {"stop-1e-4": 1e-4, "stop-1e-3": 1e-3}
# Simulated bad candidates (gradchild.py). drop_tau culls thin segments, colour, optical depth and gradient:
# renderdiff cannot see it at 1e-4 (cal-2), so gradcheck must.
FAULTS = {"sh_degree0": {"fault": "sh_degree0"}, "skip_pixels": {"fault": "skip_pixels"},
          "density_half": {"fault": "density_half"}, "sign_flip": {"fault": "sign_flip"},
          "drop_tau-1e-3": {"fault": "drop_tau", "threshold": 1e-3},
          "drop_tau-1e-4": {"fault": "drop_tau", "threshold": 1e-4}}
TRUTH_CHUNK_ROWS = 16
# The image's well-posedness per pixel, from the float64 truth itself (Book, from gd-f4): some pixels' colour
# moves by far more than float32 rounding when the ray moves by a float32-sized step (a ray in a face plane
# and through an edge; an edge clip of a segment with a large sigma, Sum tau of hundreds), and float32
# lands anywhere in that range. The jittered truth turns each camera's rays by JITTER_ULPS float32 ulps of
# angle (at depth D a ray moves JITTER_ULPS x eps32 x D, about 1e-5 at 4: a few times float32's rounding
# of the coordinates there), and the image is judged on its error beyond EXCESS_K times the largest
# change that caused, per pixel channel. A well-posed pixel's spread is its gradient times that step, far
# below any real error; a fault that moves the whole image (shift_cx's pixel) is not excused.
JITTER_ULPS = 16
EXCESS_K = MARGIN
EPS32 = float(np.finfo(np.float32).eps)
# Reported beside the image's judged metrics: the raw ones (of |a - b|), the share of channels the spread
# excused (bad by |a - b|, not by the excess), the share where EXCESS_K x the spread exceeds the bad rule's
# allowance, and the largest spread.
IMAGE_INFO = ("raw_rel_l2", "raw_max_abs", "raw_bad_fraction", "excused", "spread_bites", "spread_max")
LIMIT_MIB = 8000
TIME_LIMIT = 500.0
CALIBRATION_LIMIT = 3600.0
ANGLE = 0.6911112070083618  # NeRF synthetic's camera_angle_x
LEGO_RADIUS = 4.03
SIZE = blender.SIZE


def metrics_for(quantity: str) -> tuple:
    return METRICS.get(quantity, GRADIENT_METRICS)


# What each class is judged on; every metric is measured and reported. On a tie the image is well-posed
# (the face case's two tets are made equal) but the per-tet split of the gradients is not: gc-cal-1's
# seed-1 face job moved one in-plane segment, and so its SH gradient (sh rel_l2 2e-2), from one tet of
# the pair to the other. So the degenerate class judges its gradients by bad_fraction alone.
# Its image too (Book, from gd-f4 and gd-f4b): the tie equalises only the face pair, and the in-plane line
# still crosses the triangle's edges, where untied tets on either side of the plane meet. On a ray exactly
# in the plane and through such an edge (graze and edge about 1e-10 float32 ulps), float32's colour is no
# float64 ray's within 16 ulps (seed 5: max_abs 0.0388 raw, 0.0387 beyond the jittered spread, whose
# largest was 1.2e-3): the exact degeneracy the case is built for, not a position sensitivity. One such
# pixel is bad_fraction 9.2e-4; counting the face twice or not at all along the plane line spans many.
# So the degenerate class judges its image by bad_fraction alone, and reports rel_l2 and max_abs.
# Near the fitted model's optimum the training loss's L1 term is ill-posed in float32: its subgradient,
# sign(image - target), flips wherever the residual is within the float32 image's rounding (gd-f3: residual
# p10 4e-6, the float32 image error's p90 3.6e-6; 0.15% of pixel-channels flipped, and half of
# density_train's bad tets crossed one, against 2% of the visible tets), and near the optimum the gradient
# is a cancellation (density_train rms 1.9e-8, the linear functional's 3.5e-3). So the fitted class judges
# the image and the linear functional's gradients, and reports density_train and sh_train unjudged.
JUDGED = {"degenerate": {"image": ("bad_fraction",), "density": ("bad_fraction",), "sh": ("bad_fraction",)},
          "fitted": {"density_train": (), "sh_train": ()}}


def judged(quantity: str, cls: str) -> tuple:
    return JUDGED.get(cls, {}).get(quantity, metrics_for(quantity))


def judged_table(classes) -> dict:
    """{class: {quantity: [judged metrics]}}, for the report."""
    return {c: {q: list(judged(q, c)) for q in QUANTITIES} for c in classes}


def ceiling(quantity: str, cls: str = "regular") -> dict:
    """{metric: ceiling} for a quantity in a class; a metric without one is uncapped."""
    return CLASS_CEILINGS.get(cls, CEILINGS)["image" if quantity == "image" else "gradient"]


# --- comparison --------------------------------------------------------------------------------------

def compare(a: np.ndarray, b: np.ndarray, quantity: str, spread: np.ndarray | None = None) -> dict:
    """The metrics of a against the truth b, or {"error": ...}; with the image's spread, of the excess
    max(0, |a - b| - EXCESS_K spread), and IMAGE_INFO beside them."""
    if a.shape != b.shape:
        return {"error": f"shape {list(a.shape)}, want {list(b.shape)}"}
    a, b = a.astype(np.float64), b.astype(np.float64)
    if not np.isfinite(a).all():
        return {"error": "not finite"}
    diff = np.abs(a - b)
    norm = float(np.linalg.norm(b))
    rms = norm / math.sqrt(max(b.size, 1))
    allowance = RTOL * np.abs(b) + ATOL * rms

    def metrics(d: np.ndarray) -> dict:
        m = {"rel_l2": float(np.linalg.norm(d) / norm) if norm > 0 else float(np.linalg.norm(d)),
             "bad_fraction": float((d > allowance).mean()) if b.size else 0.0}
        if quantity == "image":
            m["max_abs"] = float(d.max()) if b.size else 0.0
        return m

    if quantity != "image" or spread is None:
        return metrics(diff)
    spread = np.asarray(spread, np.float64)
    if spread.shape != b.shape:
        return {"error": f"spread shape {list(spread.shape)}, want {list(b.shape)}"}
    excess = np.maximum(0.0, diff - EXCESS_K * spread)
    out = metrics(excess)
    out.update({f"raw_{k}": v for k, v in metrics(diff).items()})
    if b.size:
        out.update(excused=float(((diff > allowance) & (excess <= allowance)).mean()),
                   spread_bites=float((EXCESS_K * spread > allowance).mean()), spread_max=float(spread.max()))
    return out


def compare_job(got: dict, want: dict) -> dict:
    """{quantity: metrics} for every quantity the truth has; a missing one is an error. The truth's
    "image_spread" (add_spread), where it has one, is the image's spread."""
    out = {}
    for q in QUANTITIES:
        if q in want:
            spread = want.get("image_spread") if q == "image" else None
            out[q] = compare(np.asarray(got[q]), want[q], q, spread) if q in got else {"error": "missing"}
            if q in got:
                out[q]["dtype"] = str(np.asarray(got[q]).dtype)
    return out


def case_class(case: str) -> str:
    return CASE_CLASS.get(case, "regular")


def judge(job_metrics: dict, tolerances: dict, want_dtype: str | None = "float32", cls: str = "regular") -> list:
    """The failures of one job against its class's tolerances, on the metrics its class is judged on
    (JUDGED): [(quantity, metric, value, tolerance) or (quantity, error)]."""
    failures = []
    for q, m in job_metrics.items():
        if "error" in m:
            failures.append((q, m["error"]))
            continue
        if want_dtype and m.get("dtype") != want_dtype:
            failures.append((q, f"dtype {m.get('dtype')}, want {want_dtype}"))
        for name in judged(q, cls):
            if m[name] > tolerances[q][name]:
                failures.append((q, name, m[name], tolerances[q][name]))
    return failures


# --- cases --------------------------------------------------------------------------------------------

def softplus_inverse(y: np.ndarray) -> np.ndarray:
    return y + np.log(-np.expm1(-y))


def sample_params(rng, vertices: np.ndarray, tets: np.ndarray, depth=(1e-3, 10.0)) -> dict:
    """Raw densities from a log-uniform optical depth across each tet (sigma = depth / h, h the tet's
    cube-root volume), and SH whose colours reach the clamp at 0."""
    h = np.cbrt(tetmesh.signed_volumes(vertices, tets).astype(np.float64))
    x = np.exp(rng.uniform(math.log(depth[0]), math.log(depth[1]), len(tets)))
    sh = np.concatenate([rng.normal(0.0, 0.5, (len(tets), 1, 3)), rng.normal(0.0, 0.3, (len(tets), 3, 3))], 1)
    return {"density": softplus_inverse(x / h), "sh": sh}


def look_at(position, target, width: int, height: int, angle: float = ANGLE) -> dict:
    """An OpenCV camera at position looking at target, z up (y up if looking along z)."""
    position, target = np.asarray(position, np.float64), np.asarray(target, np.float64)
    forward = (target - position) / np.linalg.norm(target - position)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, down, forward, position
    return {"w2c": np.linalg.inv(c2w).tolist(), "K": blender.intrinsics(angle, width, height).tolist(),
            "width": width, "height": height}


def sphere_pose(rng, radius: float, elevation=(-0.4, 1.2)) -> np.ndarray:
    az, el = rng.uniform(0, 2 * math.pi), rng.uniform(*elevation)
    return radius * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def small_cases(rng) -> list:
    """[(name, mesh, [(camera, depth range)], tie)] of the small meshes. tie, for the face case, is the
    two tets that share the face: their params are made equal and their colour view-independent, so
    that however a renderer breaks the tie along the face, the image is the same, while counting the
    face twice or not at all is not."""
    meshes = {n: tetmesh.build(n, seed=int(rng.integers(2 ** 31))) for n in (40, 400, 4000)}
    m = meshes[400]
    inner = np.nonzero(np.abs(m.vertices).max(1) < 1.0)[0]
    v = m.vertices[rng.choice(inner)].astype(np.float64)
    t = int(rng.choice(np.nonzero(m.neighbors[:, 3] >= 0)[0]))  # face 3 (vertices 0-2) is shared
    a, b, c = m.vertices[m.tets[t][:3]].astype(np.float64)
    u = (b - a) / np.linalg.norm(b - a)
    g = (a + b + c) / 3
    axis = np.eye(3)[rng.integers(3)] * rng.choice([-1.0, 1.0])
    close = 1.8 * axis + 0.05 * rng.normal(size=3) * (1 - np.abs(axis))
    wide = (1e-3, 10.0)
    return [
        ("ring-40", meshes[40], [(look_at(sphere_pose(rng, 4.0), [0, 0, 0], 16, 16), wide) for _ in range(2)], None),
        ("ring-400", m, [(look_at(sphere_pose(rng, 4.0), [0, 0, 0], 32, 32), wide) for _ in range(2)], None),
        ("close-400", m, [(look_at(close, [0, 0, 0], 32, 32), wide)], None),
        ("ring-4000", meshes[4000], [(look_at(sphere_pose(rng, 4.0), [0, 0, 0], 64, 64), wide) for _ in range(2)],
         None),
        # Odd sizes: the centre pixel's ray is the optical axis, through the vertex / in the face's plane.
        ("vertex-400", m, [(look_at(v + 4.0 * sphere_pose(rng, 1.0), v, 33, 33), wide)], None),
        ("face-400", m, [(look_at(g + 6.0 * u, g, 33, 33), wide)], (t, int(m.neighbors[t, 3]))),
        ("thin-400", m, [(look_at(sphere_pose(rng, 4.0), [0, 0, 0], 32, 32), (1e-5, 2e-3))], None),
        # Nearly opaque: after five tets T is below e^-25. Not deeper (Book, from gd-f4b): at an optical depth of
        # 30 to 60 a tet, sigma is in the hundreds, and float32's rounding of a short front clip's ends at an
        # edge (about 5e-7) moves its alpha by about 1e-4, the errors seen (1.2e-4 to 3.3e-4 on 2.2% of seed
        # 4's channels), which no float32 renderer avoids and the jittered spread cannot model. The fitted
        # lego model's segments reach an optical depth of about 1.2 (p90 0.07).
        ("opaque-400", m, [(look_at(sphere_pose(rng, 4.0), [0, 0, 0], 32, 32), (5.0, 10.0))], None),
    ]


def tie_params(params: dict, tie) -> dict:
    """params with the tie's two tets given the first one's density and DC colour, and no linear SH."""
    if tie is None:
        return params
    a, b = tie
    params["density"][b] = params["density"][a]
    params["sh"][[a, b], 1:] = 0.0
    params["sh"][b, 0] = params["sh"][a, 0]
    return params


def lego_cameras(rng, train: Path, quick: bool) -> list:
    """[(camera, target image or None)]: train views with their images, and a random pose."""
    split = blender.load_split(train, "train", SIZE)
    picks = rng.choice(len(split.names), 1 if quick else 2, replace=False)
    out = [({"w2c": split.w2c[i].tolist(), "K": split.K.tolist(), "width": split.width, "height": split.height},
            split.images[i].astype(np.float32) / 255.0) for i in picks]
    if not quick:
        out.append((look_at(sphere_pose(rng, LEGO_RADIUS, (0.05, 1.3)), [0, 0, 0], SIZE, SIZE), None))
    return out


def write_cases(inputs: Path, seed: int, lego_mesh: Path, train: Path, quick: bool = False,
                fitted: Path | None = None, small_only: bool = False) -> dict:
    """Writes the cases into inputs (which must not exist) and returns cases.json's content."""
    rng = np.random.default_rng(seed)
    inputs.mkdir()
    for d in ("meshes", "params", "cotangents", "targets"):
        (inputs / d).mkdir()
    cases = {"seed": seed, "meshes": {}, "jobs": [], "cases": []}

    def add(case: str, mesh_name: str, mesh, cams: list, param_sets, set_classes=()) -> None:
        """set_classes: a class per param set, where a set's class is not its case's (lego's fitted set)."""
        cases["cases"].append({"name": case, "class": case_class(case), "mesh": mesh_name, "tets": int(len(mesh.tets)),
                               "views": len(cams), "size": [cams[0][0]["width"], cams[0][0]["height"]],
                               "set_classes": {"abc"[j]: c for j, c in enumerate(set_classes) if c}})
        for k, (camera, target, depth) in enumerate(cams):
            sets = param_sets(depth)
            cot = rng.normal(size=(camera["height"], camera["width"], 3)).astype(np.float32)
            for j, params in enumerate(sets):
                jid = f"{case}-{k}-{'abc'[j]}"
                np.savez(inputs / "params" / f"{jid}.npz", density=params["density"], sh=params["sh"])
                np.save(inputs / "cotangents" / f"{jid}.npy", cot)
                cls = (set_classes[j] if j < len(set_classes) else None) or case_class(case)
                job = {"id": jid, "case": case, "class": cls, "mesh": mesh_name, "camera": camera,
                       "params": f"params/{jid}.npz", "cotangent": f"cotangents/{jid}.npy", "target": None}
                if target is not None:
                    np.save(inputs / "targets" / f"{jid}.npy", target)
                    job["target"] = f"targets/{jid}.npy"
                cases["jobs"].append(job)

    for case, mesh, cams, tie in small_cases(rng):
        name = f"m{len(mesh.tets)}-{mesh.meta['sha256'][:8]}"
        if name not in cases["meshes"]:
            tetmesh.save(mesh, inputs / "meshes" / f"{name}.npz")
            cases["meshes"][name] = f"meshes/{name}.npz"
        add(case, name, mesh, [(c, None, d) for c, d in cams],
            lambda d, mesh=mesh, tie=tie: [tie_params(sample_params(rng, mesh.vertices, mesh.tets, d), tie)
                                           for _ in range(2)])
    if not small_only:
        shutil.copyfile(lego_mesh, inputs / "meshes" / "lego.npz")
        cases["meshes"]["lego"] = "meshes/lego.npz"
        lego = tetmesh.load(inputs / "meshes" / "lego.npz")
        base = None
        if fitted is not None:
            import tetloop
            arrays, meta = tetloop.load_model(fitted)
            if meta.get("mesh_sha256") != lego.meta["sha256"] or "sh" not in arrays:
                raise ValueError(f"{fitted} is not a tet-layout model of the lego mesh")
            base = {"density": arrays["density"].astype(np.float64), "sh": arrays["sh"].astype(np.float64)}

        def lego_sets(_depth):
            sets = [sample_params(rng, lego.vertices, lego.tets) for _ in range(2)]
            if base is not None:
                sets.append({"density": base["density"] + rng.normal(0, 0.1, base["density"].shape),
                             "sh": base["sh"] + rng.normal(0, 0.02, base["sh"].shape)})
            return sets

        add("lego", "lego", lego, [(c, t, None) for c, t in lego_cameras(rng, train, quick)], lego_sets,
            (None, None, FITTED_CLASS) if base is not None else ())
    (inputs / "cases.json").write_text(json.dumps(cases) + "\n")
    return cases


# --- children -----------------------------------------------------------------------------------------

def run_child(spec_: dict, read: list, out: Path, log: Path, device: str, limit: float, confine=landlock.confine,
              python: str = sys.executable, nvml=None, script: str = "gradchild.py") -> dict:
    """Runs gradchild.py (or another child of this directory, graddiag's) confined; {"status": exit status or
    None, "seconds", "nvml"}."""
    out.mkdir()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None
    preexec = confine(read=[str(HERE), *[str(p) for p in read]], out=str(out), gpu=gpu)
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "CUDA_VISIBLE_DEVICES", "LANG")}
    env.update(PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TMPDIR=str(out), HOME=str(out),
               CUDA_CACHE_PATH=str(out / ".nv"), PYTHONDONTWRITEBYTECODE="1")
    start = time.monotonic()
    with open(log, "xb") as f:
        proc = subprocess.Popen([python, "-I", str(HERE / script), json.dumps(spec_)], env=env,
                                stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, preexec_fn=preexec,
                                start_new_session=True, cwd=str(out))

        def kill():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        watch = None
        if nvml is not None:
            import memcap
            card = nvml.card(gpu)
            watch = memcap.Watch(lambda: nvml.processes(card), root_pid=proc.pid, limit_mib=LIMIT_MIB, on_over=kill)
            watch.__enter__()
        try:
            status = proc.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            kill()
            proc.wait()
            status = None
        finally:
            if watch is not None:
                watch.__exit__(None, None, None)
    out_ = {"status": status, "seconds": round(time.monotonic() - start, 3)}
    if watch is not None:
        out_["nvml"] = watch.result()
    return out_


def child_failure(name: str, run: dict, log: Path) -> str | None:
    if run.get("nvml", {}).get("over_limit"):
        return f"the {name} child went over {LIMIT_MIB} MiB"
    if run["status"] is None:
        return f"the {name} child ran past its time limit"
    if run["status"] != 0:
        tail = log.read_bytes()[-1500:].decode("utf-8", "replace") if log.exists() else ""
        return f"the {name} child failed with exit status {run['status']}: {tail}"
    return None


def jitter_cameras(camera: dict) -> list:
    """The camera four times, its principal point moved by +-JITTER_ULPS float32 ulps of angle in x, then
    in y (fx and fy pixels a radian): each ray turns by about that."""
    K = np.asarray(camera["K"], np.float64)
    out = []
    for axis in (0, 1):
        step = JITTER_ULPS * EPS32 * K[axis, axis]
        for sign in (1.0, -1.0):
            moved = K.copy()
            moved[axis, 2] += sign * step
            out.append(dict(camera, K=moved.tolist()))
    return out


def link(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        try:
            os.link(src, dest)
        except OSError:
            shutil.copyfile(src, dest)


def add_spread(work: Path, jobs: list, device: str, confine=landlock.confine, python: str = sys.executable,
               nvml=None, limit: float = TIME_LIMIT) -> tuple:
    """The jittered truth of jobs (whose truth is in work/truth): their params, meshes and cotangents linked
    into work/jitter-inputs with four jittered cameras each (jitter_cameras), rendered by gradchild in its
    forward mode in float64, and each job's spread, the largest |jittered - truth| per pixel channel, written
    into its truth npz as "image_spread". (the child's run, a problem or None)."""
    inputs, jit = work / "inputs", work / "jitter-inputs"
    cases = json.loads((inputs / "cases.json").read_text())
    entries = []
    for job in jobs:
        for rel in (cases["meshes"][job["mesh"]], job["params"], job["cotangent"]):
            link(inputs / rel, jit / rel)
        entries += [dict(job, id=f"{job['id']}-j{k}", camera=cam, target=None)
                    for k, cam in enumerate(jitter_cameras(job["camera"]))]
    # Only the jobs' own meshes: gradchild loads every mesh cases.json lists, and only these are linked.
    meshes = {m: cases["meshes"][m] for m in sorted({j["mesh"] for j in jobs})}
    (jit / "cases.json").write_text(json.dumps(dict(cases, jobs=entries, meshes=meshes)) + "\n")
    run = run_child({"inputs": str(jit), "out": str(work / "jitter"), "renderer": "tetref", "dtype": "float64",
                     "device": device, "forward": True,
                     "variants": [{"name": "jitter", "chunk_rows": TRUTH_CHUNK_ROWS}]},
                    [jit], work / "jitter", work / "jitter.log", device, limit, confine, python, nvml)
    problem = child_failure("jittered truth", run, work / "jitter.log")
    if problem:
        return run, problem
    results = json.loads((work / "jitter" / "results.json").read_text())["jitter"]
    for job in jobs:
        path = work / "truth" / "truth" / f"{job['id']}.npz"
        if not path.exists():
            return run, f"the truth has no {job['id']}"
        with np.load(path) as z:
            truth = {k: z[k] for k in z.files if k != "image_spread"}
        spread = np.zeros(truth["image"].shape)
        for k in range(4):
            jid = f"{job['id']}-j{k}"
            if results.get(jid, {}).get("error", "not run"):
                return run, f"the jittered truth failed on {jid}: {results.get(jid, {}).get('error', 'not run')}"
            with np.load(work / "jitter" / "jitter" / f"{jid}.npz") as z:
                spread = np.maximum(spread, np.abs(z["image"].astype(np.float64) - truth["image"]))
        np.savez(path, **truth, image_spread=spread)
    return run, None


def lego_mesh_ok(path: Path) -> str | None:
    want = json.loads((HERE / "freeze-size.json").read_text())["scenes"]["lego"]["mesh_sha256"]
    got = tetmesh.load(path).meta["sha256"]
    return None if got == want else f"{path} is mesh {got[:12]}, not the frozen lego mesh {want[:12]}"


def open_nvml(device: str):
    if device != "cuda":
        return None
    import memcap
    return memcap.Nvml()


# --- the check ----------------------------------------------------------------------------------------

def check(candidate: Path, build_dir: Path, frozen: Path, train: Path, quick: bool = False, seed: int | None = None,
          device: str = "cuda", confine=landlock.confine, python: str = sys.executable, nvml=None,
          workdir: Path | None = None) -> dict:
    replay = seed is not None
    seed = seed if replay else int.from_bytes(os.urandom(8), "little") >> 1
    report = {"check": "gradcheck", "seed": seed, "replay": replay, "quick": quick, "device": device}

    def failed(reason: str, **kw) -> dict:
        return {**report, **kw, "reason": reason, "passed": False}

    try:
        freeze = json.loads((frozen / "freeze.json").read_text())
        tolerances = freeze["gradcheck"]["tolerances"]
    except (OSError, KeyError, ValueError) as e:
        return failed(f"no gradcheck tolerances frozen in {frozen}/freeze.json: {e}")
    report["freeze_sha256"] = refcommon.file_sha256(frozen / "freeze.json")
    try:
        import build
        build.verify(build_dir, candidate)
    except (OSError, ValueError, KeyError) as e:
        return failed(f"the build does not match the candidate: {e}")
    lego_mesh = frozen / "meshes" / "lego.npz"
    problem = lego_mesh_ok(lego_mesh)
    if problem:
        return failed(problem)
    fitted = refcommon.frozen_model(frozen, "lego")
    work = Path(tempfile.mkdtemp(prefix="gradcheck-", dir=workdir))
    try:
        cases = write_cases(work / "inputs", seed, lego_mesh, train, quick, fitted if fitted.exists() else None)
        report["cases"] = cases["cases"]
        report["classes"] = {j["id"]: j["class"] for j in cases["jobs"]}
        missing = sorted({j["class"] for j in cases["jobs"]} - set(tolerances))
        if missing:
            return failed(f"no gradcheck tolerances frozen for the classes {missing} in {frozen}/freeze.json")
        nvml = nvml if nvml is not None else open_nvml(device)
        runs = {}
        runs["candidate"] = run_child({"inputs": str(work / "inputs"), "out": str(work / "candidate"),
                                       "renderer": str(build_dir.resolve()), "dtype": "float32", "device": device,
                                       "variants": [{"name": "candidate"}]},
                                      [work / "inputs", build_dir.resolve()], work / "candidate",
                                      work / "candidate.log", device, TIME_LIMIT, confine, python, nvml)
        report["children"] = runs
        problem = child_failure("candidate", runs["candidate"], work / "candidate.log")
        if problem:
            return failed(problem)
        runs["truth"] = run_child({"inputs": str(work / "inputs"), "out": str(work / "truth"), "renderer": "tetref",
                                   "dtype": "float64", "device": device,
                                   "variants": [{"name": "truth", "chunk_rows": TRUTH_CHUNK_ROWS}]},
                                  [work / "inputs"], work / "truth", work / "truth.log", device, TIME_LIMIT,
                                  confine, python, nvml)
        problem = child_failure("truth", runs["truth"], work / "truth.log")
        if problem:
            return failed(problem)
        truth_results = json.loads((work / "truth" / "results.json").read_text())["truth"]
        for job in cases["jobs"]:
            if truth_results.get(job["id"], {}).get("error"):
                return failed(f"the truth failed on {job['id']}: {truth_results[job['id']]['error']}")
        runs["jitter"], problem = add_spread(work, cases["jobs"], device, confine, python, nvml)
        if problem:
            return failed(problem)
        results = json.loads((work / "candidate" / "results.json").read_text())["candidate"]
        jobs, failures = {}, []
        for job in cases["jobs"]:
            jid = job["id"]
            if truth_results.get(jid, {}).get("error"):
                return failed(f"the truth failed on {jid}: {truth_results[jid]['error']}")
            rec = results.get(jid, {"error": "not run"})
            found = []
            if rec.get("error"):
                found.append(("render", rec["error"]))
            elif not rec.get("inputs_unchanged"):
                found.append(("inputs", "the call changed its inputs"))
            else:
                with np.load(work / "candidate" / "candidate" / f"{jid}.npz") as z:
                    got = {k: z[k] for k in z.files}
                with np.load(work / "truth" / "truth" / f"{jid}.npz") as z:
                    want = {k: z[k] for k in z.files}
                m = compare_job(got, want)
                found = judge(m, tolerances[job["class"]], cls=job["class"])
                jobs[jid] = {q: {k: v for k, v in qm.items() if k != "dtype"} for q, qm in m.items()}
            failures += [[jid, *f] for f in found]
        report.update(jobs=jobs, failures=failures[:50], failure_count=len(failures))
        if failures:
            return failed(f"{len(failures)} failures; the first: {failures[0]}")
        return {**report, "passed": True}
    except Exception as e:  # noqa: BLE001 - the gate needs a report, not a traceback
        return failed(f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --- calibration --------------------------------------------------------------------------------------

def calibration_variants() -> list:
    out = []
    for sort in VARIANTS["sort"]:
        for scan in VARIANTS["scan"]:
            for rows in VARIANTS["chunk_rows"]:
                for r in range(REPEATS):
                    out.append({"name": f"{sort}-{scan}-{rows}-r{r}", "kind": "variant", "sort": sort, "scan": scan,
                                "chunk_rows": rows})
    out += [{"name": n, "kind": "probe", "stop_below": t} for n, t in PROBES.items()]
    out += [{"name": f"fault-{n}", "kind": "fault", **spec} for n, spec in FAULTS.items()]
    return out


def tolerances_from(maxima: dict, cls: str = "regular") -> tuple:
    """(tolerances, findings) of one class from the reference's maxima {quantity: {metric: value}}:
    MARGIN x the maximum (bad_fraction at least its floor), capped by CEILINGS in the CEILED classes on the
    metrics the class is judged on (JUDGED); a reported-only metric is neither capped nor a finding."""
    tol, findings = {}, []
    for q, ms in maxima.items():
        tol[q] = {}
        for name, value in ms.items():
            t = MARGIN * value
            if name == "bad_fraction":
                t = max(t, BAD_FRACTION_FLOOR)
            cap = ceiling(q, cls).get(name) if cls in CEILED and name in judged(q, cls) else None
            if cap is not None:
                if value > cap:
                    findings.append(f"{cls}: the reference's own float32 {q}.{name} reaches {value:.3g}, "
                                    f"above the ceiling {cap:g}")
                t = min(t, cap)
            tol[q][name] = t
    return tol, findings


def worst(per_job: dict, tolerances: dict | None = None, classes: dict | None = None, cls: str | None = None) -> dict:
    """{quantity: {metric: the largest value (or value / tolerance) over the jobs}}; with classes (job id
    -> class) and cls, over that class's jobs only."""
    out = {}
    for jid, m in per_job.items():
        if cls is not None and classes[jid] != cls:
            continue
        for q, qm in m.items():
            if "error" in qm:
                continue
            for name in metrics_for(q):
                v = qm[name] / tolerances[q][name] if tolerances else qm[name]
                out.setdefault(q, {})[name] = max(out.get(q, {}).get(name, 0.0), v)
    return out


def calibrate(mesh: Path, train: Path, out: Path, seeds: int = 10, fitted: Path | None = None,
              device: str = "cuda", confine=landlock.confine, python: str = sys.executable, nvml=None,
              small_only: bool = False) -> dict:
    report = {"check": "gradcheck-calibration", "seeds": [], "rtol": RTOL, "atol": ATOL, "margin": MARGIN,
              "ceilings": CEILINGS, "class_ceilings": CLASS_CEILINGS, "ceiled_classes": list(CEILED),
              "fault_separation": FAULT_SEPARATION,
              "truth_chunk_rows": TRUTH_CHUNK_ROWS,
              # The fitted model the lego case was measured on, or null: freezepkg freezes only a
              # calibration measured on the model it freezes.
              "fitted_sha256": refcommon.file_sha256(fitted) if fitted is not None else None}
    if out.exists():
        raise ValueError(f"{out} exists")
    if not small_only:
        problem = lego_mesh_ok(mesh)
        if problem:
            raise ValueError(problem)
    out.mkdir(parents=True)
    nvml = nvml if nvml is not None else open_nvml(device)
    variants = calibration_variants()
    per_seed = []
    for s in range(seeds):
        seed = int.from_bytes(os.urandom(8), "little") >> 1
        work = out / f"seed-{s}"
        try:
            work.mkdir()
            cases = write_cases(work / "inputs", seed, mesh, train, False, fitted, small_only)
            truth = run_child({"inputs": str(work / "inputs"), "out": str(work / "truth"), "renderer": "tetref",
                               "dtype": "float64", "device": device,
                               "variants": [{"name": "truth", "chunk_rows": TRUTH_CHUNK_ROWS}]},
                              [work / "inputs"], work / "truth", work / "truth.log", device, TIME_LIMIT, confine,
                              python, nvml)
            problem = child_failure("truth", truth, work / "truth.log")
            if problem:
                raise RuntimeError(problem)
            jitter, problem = add_spread(work, cases["jobs"], device, confine, python, nvml)
            if problem:
                raise RuntimeError(problem)
            ref = run_child({"inputs": str(work / "inputs"), "out": str(work / "variants"), "renderer": "tetref",
                             "dtype": "float32", "device": device, "variants": variants,
                             "compare_to": str(work / "truth")},
                            [work / "inputs", work / "truth"], work / "variants", work / "variants.log", device,
                            CALIBRATION_LIMIT, confine, python, nvml)
            problem = child_failure("variants", ref, work / "variants.log")
            if problem:
                raise RuntimeError(problem)
            metrics = json.loads((work / "variants" / "metrics.json").read_text())
            results = json.loads((work / "variants" / "results.json").read_text())
            errors = [(v, j, r["error"]) for v, jobs in results.items() for j, r in jobs.items() if r["error"]]
            if errors:
                raise RuntimeError(f"the reference failed: {errors[:3]}")
            per_seed.append((metrics, {j["id"]: j["class"] for j in cases["jobs"]}))
            report["seeds"].append({"seed": seed, "truth": truth, "jitter": jitter, "variants": ref})
        finally:
            shutil.rmtree(work, ignore_errors=True)
    kinds = {v["name"]: v["kind"] for v in variants}
    present = sorted({c for _, classes in per_seed for c in classes.values()}, key=CLASSES.index)
    maxima, tolerances, findings, probes, faults = {}, {}, [], {}, {}
    for cls in present:
        mx = {}
        for metrics, classes in per_seed:
            for name, jobs in metrics.items():
                if kinds[name] == "variant":
                    for q, ms in worst(jobs, classes=classes, cls=cls).items():
                        for k, v in ms.items():
                            mx.setdefault(q, {})[k] = max(mx.get(q, {}).get(k, 0.0), v)
        maxima[cls] = mx
        tolerances[cls], found = tolerances_from(mx, cls)
        findings += found
    def ratios_of(name: str, cls: str, metrics, classes) -> tuple:
        """({judged quantity.metric: worst value / tolerance}, {the reported-only ones: the same})."""
        both = ({}, {})
        for q, ms in worst(metrics[name], tolerances[cls], classes, cls).items():
            for k, v in ms.items():
                both[0 if k in judged(q, cls) else 1][f"{q}.{k}"] = v
        return both

    for name, kind in kinds.items():
        if kind == "probe":
            probes[name] = {}
            for cls in present:
                worst_judged, worst_reported = {}, {}
                for metrics, classes in per_seed:
                    for into, got in zip((worst_judged, worst_reported), ratios_of(name, cls, metrics, classes)):
                        for key, v in got.items():
                            into[key] = max(into.get(key, 0.0), v)
                probes[name][cls] = {"worst_ratio": worst_judged, "reported_ratio": worst_reported,
                                     "passes": all(v <= 1.0 for v in worst_judged.values())}
        elif kind == "fault":
            # Per class, the best catching judged metric in each seed; the separation is the smallest of
            # those. Every metric's separation too (its smallest over the seeds), for the chapter's table.
            faults[name] = {}
            for cls in present:
                best, table, reported = [], {}, {}
                for metrics, classes in per_seed:
                    got, other = ratios_of(name, cls, metrics, classes)
                    key = max(got, key=got.get)
                    best.append((got[key], key))
                    for into, src in ((table, got), (reported, other)):
                        for k, v in src.items():
                            into[k] = min(into.get(k, math.inf), v)
                low = min(best)
                faults[name][cls] = {"separation": low[0], "by": low[1], "enough": low[0] >= FAULT_SEPARATION,
                                     "per_seed": [v for v, _ in best], "per_seed_by": [k for _, k in best],
                                     "per_metric": table, "reported_metric": reported}
    # PER_JOB_CLASSES job by job (the largest over the variants), beside their class maxima.
    per_job = {}
    for s_, (metrics, classes) in enumerate(per_seed):
        for name, jobs in metrics.items():
            if kinds[name] != "variant":
                continue
            for jid, m in jobs.items():
                if classes[jid] not in PER_JOB_CLASSES:
                    continue
                row = per_job.setdefault(f"seed-{s_}/{jid}", {})
                for q, ms in worst({jid: m}).items():
                    for k, v in ms.items():
                        row[f"{q}.{k}"] = max(row.get(f"{q}.{k}", 0.0), v)
                for k in IMAGE_INFO:
                    if k in m.get("image", {}):
                        row[f"image.{k}"] = max(row.get(f"image.{k}", 0.0), m["image"][k])
    # Per class, over the variants: the image's IMAGE_INFO at its largest, so the excess rule's effect (the raw
    # metrics it replaced, the share it excused, where the spread bites) is on the record beside the maxima.
    image_spread = {}
    for metrics, classes in per_seed:
        for name, jobs in metrics.items():
            if kinds[name] != "variant":
                continue
            for jid, m in jobs.items():
                row = image_spread.setdefault(classes[jid], {})
                for k in IMAGE_INFO:
                    if k in m.get("image", {}):
                        row[k] = max(row.get(k, 0.0), m["image"][k])
    unceiled = [c for c in present if c not in CEILED]
    report.update(maxima=maxima, tolerances=tolerances, findings=findings, probes=probes, faults=faults,
                  per_job=per_job, judged=judged_table(present), image_spread=image_spread,
                  jitter={"ulps": JITTER_ULPS, "excess_k": EXCESS_K},
                  review=[f"{c}: no fixed ceiling; its tolerances are MARGIN x the measured maximum" for c in unceiled],
                  proposed={"gradcheck": {"tolerances": tolerances, "judged": judged_table(present), "rtol": RTOL,
                                          "atol": ATOL}})
    (out / "calibration.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate")
    ap.add_argument("--build")
    ap.add_argument("--scene", choices=("lego",), default="lego")
    ap.add_argument("--frozen")
    ap.add_argument("--train", required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--report")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--mesh")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--fitted")
    args = ap.parse_args(argv)
    if args.calibrate:
        if not (args.mesh and args.out):
            ap.error("--calibrate needs --mesh and --out")
        report = calibrate(Path(args.mesh), Path(args.train), Path(args.out), args.seeds,
                           Path(args.fitted) if args.fitted else None, args.device)
        print(json.dumps({k: report[k] for k in ("tolerances", "findings", "probes", "faults")}, indent=1))
        return 0
    if not (args.candidate and args.build and args.frozen):
        ap.error("the check needs --candidate, --build and --frozen")
    if args.seed is not None and args.report:
        print("gradcheck: --seed replays a recorded seed by hand; the gate's form (--report) always draws fresh",
              file=sys.stderr)
        return 2
    refcommon.stderr_to_log(args.report)
    report = check(Path(args.candidate), Path(args.build), Path(args.frozen), Path(args.train), args.quick, args.seed,
                   args.device)
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
