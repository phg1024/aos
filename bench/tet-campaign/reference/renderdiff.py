"""Gate check `renderdiff`: a candidate's images on its inference path against the reference's, on the
lego mesh, from many poses.

    python3 -I renderdiff.py --candidate DIR --build DIR --scene lego --frozen DIR
        [--quick] [--seed N] [--device cuda] [--report OUT.json]
    python3 -I renderdiff.py --calibrate --mesh LEGO.npz --out DIR [--seeds 10] [--fitted MODEL.npz]
        [--device cuda]

gradcheck judges render and backward; this judges render() under torch.no_grad with params that do
not require grad, the path bench.py's render-speed number times, at full resolution on the frozen lego
mesh, with params like a fit's. It is gradcheck's machinery (gradcheck.run_child, gradchild.py in its
forward mode): a fresh seed per invocation (--seed replays and is refused with --report), the cases
in a new directory, two confined children watched by memcap (the candidate in float32, then the truth,
tetref in float64 at gradcheck.TRUTH_CHUNK_ROWS), the arrays deleted whatever happens.

The model: one sampled set (gradcheck.sample_params), and frozen-models/lego.npz (refcommon.frozen_model) (the freeze-time
reference fit) with fresh noise, or until it exists a second sampled set. Each pose is rendered with every set, in turn,
in one child, so an image cached across a change of params fails.

The poses, in classes (CLASSES), all drawn fresh, none from a test split:
- ring: radius 4.03 around the object, 400 x 400, the centred K;
- near: cameras just outside a face of the mesh's box, at a distance d beyond it in NEAR_DEPTH (half of
  them in NEAR_DEPTH_CLOSER), aimed inward; and grazing ones, aimed past the object. Each pose's
  nearest vertex depth is in the report;
- frame: non-square sizes, an off-centre principal point, a wide and a narrow angle (the interface
  takes any width, height and K).
A pose with a mesh vertex at depth MIN_DEPTH or less is drawn again (the reference refuses a camera
with any vertex at depth <= 0, so no candidate is asked about one), and so is one whose candidate
pairs (pixel centres inside a tet's screen box, counted as the reference counts them, in numpy:
candidate_pairs) exceed PAIR_FACTOR times the median ring pose's: a near pose costs a bounded multiple
of a ring pose, so an honest candidate cannot time out on it. The cap and every pose's pairs are in
the report.

Per frame, against the truth, both clamped to [0, 1] as scoring clamps them: psnr; max_abs, the
largest error of any channel; bad_fraction, the share of pixels with a channel off by more than
BAD_LEVEL (visible at 8 bits). Each against its class's frozen tolerance (<frozen>/freeze.json,
"renderdiff"): psnr at least its floor, the others at most theirs. Also: [H, W, 3], float32, finite,
and the inputs unchanged.

--calibrate measures the tolerances from the reference alone, as gradcheck's does: per seed the
truth, then the reference in float32 over gradcheck's VARIANTS x REPEATS, gradcheck's two
early-termination probes, and FAULTS. Per class: the psnr floor is max(the worst psnr - PSNR_MARGIN_DB,
PSNR_FLOOR_MIN) (6 dB is gradcheck's 4x on the squared error); max_abs and bad_fraction are MARGIN x the
largest seen (bad_fraction at least BAD_FRACTION_FLOOR, one pixel), at most their CEILINGS. A reference
value past a ceiling, or a psnr below PSNR_FLOOR_MIN, is a finding. Each fault's separation is its best
metric's ratio to the tolerance (for psnr, the squared error's: 10^((floor - psnr) / 10)), at least
gradcheck.FAULT_SEPARATION. It writes <out>/calibration.json, with the near class's pairs and the
truth's seconds a frame; nothing is frozen by it.

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradcheck  # noqa: E402
import landlock  # noqa: E402
import refcommon  # noqa: E402
import tetmesh  # noqa: E402

CLASSES = ("ring", "near", "frame")
METRICS = ("psnr", "max_abs", "bad_fraction")
BAD_LEVEL = 1.0 / 255.0
PSNR_MARGIN_DB = 10 * math.log10(gradcheck.MARGIN)
PSNR_FLOOR_MIN = 50.0
PSNR_CAP = 300.0
# max_abs at 0.04 (about 10/255): the reference's own float32 single-pixel spikes (face-plane ties) reached
# 0.0100 in cal-f1, and the psnr floor already refuses an error of 0.04 over more than a few pixels.
CEILINGS = {"max_abs": 0.04, "bad_fraction": 1e-3}
BAD_FRACTION_FLOOR = 1e-5  # about one pixel of the smallest frame (320 x 400)
MARGIN = gradcheck.MARGIN
POSES = {"ring": 8, "near": 6, "frame": 6}
QUICK_POSES = {"ring": 2, "near": 1, "frame": 1}
# A close camera's distance beyond the mesh box's face (not a vertex's depth: its tilt brings the box's far
# corners closer, about 0.08 of this at the most). Half the close poses are drawn in the nearer range, so
# vertices nearer than gradchild.Z_NEAR are always present (cal-2: a near-plane fault went unseen at 0.02-0.2).
NEAR_DEPTH = (0.02, 0.2)
NEAR_DEPTH_CLOSER = (0.005, 0.04)
MIN_DEPTH = 1e-3
PAIR_FACTOR = 4.0
REDRAWS = 200
FAULTS = {"sh_degree0": {"fault": "sh_degree0"}, "near_cull": {"fault": "near_cull"},
          "shift_cx": {"fault": "shift_cx"}, "drop_tau-1e-3": {"fault": "drop_tau", "threshold": 1e-3},
          "drop_tau-1e-4": {"fault": "drop_tau", "threshold": 1e-4}}
SIZE = gradcheck.SIZE
ANGLE = gradcheck.ANGLE


# --- comparison ---------------------------------------------------------------------------------------

def compare_frame(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {"error": f"shape {list(a.shape)}, want {list(b.shape)}"}
    a64 = a.astype(np.float64)
    if not np.isfinite(a64).all():
        return {"error": "not finite"}
    d = np.abs(np.clip(a64, 0, 1) - np.clip(b.astype(np.float64), 0, 1))
    mse = float((d ** 2).mean())
    # Capped, so that an exact match stays a JSON number.
    return {"psnr": PSNR_CAP if mse == 0 else min(-10 * math.log10(mse), PSNR_CAP), "max_abs": float(d.max()),
            "bad_fraction": float((d.max(-1) > BAD_LEVEL).mean())}


def compare_job(got: dict, want: dict) -> dict:
    if "image" not in got:
        return {"image": {"error": "missing"}}
    m = compare_frame(np.asarray(got["image"]), want["image"])
    m["dtype"] = str(np.asarray(got["image"]).dtype)
    return {"image": m}


def judge(job_metrics: dict, tolerances: dict, want_dtype: str | None = "float32") -> list:
    m = job_metrics["image"]
    if "error" in m:
        return [("image", m["error"])]
    out = []
    if want_dtype and m.get("dtype") != want_dtype:
        out.append(("image", f"dtype {m.get('dtype')}, want {want_dtype}"))
    if m["psnr"] < tolerances["psnr"]:
        out.append(("image", "psnr", m["psnr"], tolerances["psnr"]))
    for k in ("max_abs", "bad_fraction"):
        if m[k] > tolerances[k]:
            out.append(("image", k, m[k], tolerances[k]))
    return out


def ratio(metric: str, value: float, tolerance: float) -> float:
    """How far past its tolerance a value is: 1 at the tolerance, above 1 beyond it."""
    if metric == "psnr":
        return 10 ** ((tolerance - value) / 10)
    return value / tolerance


# --- poses --------------------------------------------------------------------------------------------

def screen_boxes(vertices: np.ndarray, tets: np.ndarray, camera: dict) -> tuple:
    """(depths [V], boxes c0, c1, r0, r1 [T]) as the reference's screen_boxes computes them."""
    w2c, K = np.asarray(camera["w2c"]), np.asarray(camera["K"])
    W, H = int(camera["width"]), int(camera["height"])
    cam = vertices.astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = cam[:, 0] / z * K[0, 0] + K[0, 2]
        w = cam[:, 1] / z * K[1, 1] + K[1, 2]
    tu, tw = u[tets], w[tets]
    c0 = np.clip(np.ceil(tu.min(1) - 0.5), 0, None)
    c1 = np.clip(np.floor(tu.max(1) - 0.5), None, W - 1)
    r0 = np.clip(np.ceil(tw.min(1) - 0.5), 0, None)
    r1 = np.clip(np.floor(tw.max(1) - 0.5), None, H - 1)
    return z, (c0, c1, r0, r1)


def candidate_pairs(vertices: np.ndarray, tets: np.ndarray, camera: dict) -> int:
    """The (pixel, tet) candidate pairs of a frame: the pixel centres in each tet's screen box."""
    _, (c0, c1, r0, r1) = screen_boxes(vertices, tets, camera)
    return int((np.clip(c1 - c0 + 1, 0, None) * np.clip(r1 - r0 + 1, 0, None)).sum())


def min_depth(vertices: np.ndarray, camera: dict) -> float:
    w2c = np.asarray(camera["w2c"])
    return float((vertices.astype(np.float64) @ w2c[2, :3] + w2c[2, 3]).min())


def ring_pose(rng) -> dict:
    return gradcheck.look_at(gradcheck.sphere_pose(rng, gradcheck.LEGO_RADIUS, (0.05, 1.3)), [0, 0, 0], SIZE, SIZE)


def near_pose(rng, vertices: np.ndarray, grazing: bool, closer: bool = False) -> dict:
    """A close camera: a distance d in NEAR_DEPTH (NEAR_DEPTH_CLOSER with closer) beyond a face of the
    mesh's box, looking in along the face's normal, tilted by at most 0.4 d (so the box's far corners
    stay in front); or a grazing one, outside the box's corner sphere, aimed past the object's side."""
    if grazing:
        pos = gradcheck.sphere_pose(rng, rng.uniform(2.8, 3.5), (-0.2, 0.9))
        side = np.cross(pos, [0.0, 0.0, 1.0])
        target = side / np.linalg.norm(side) * rng.uniform(0.6, 1.2) * rng.choice([-1.0, 1.0])
        return gradcheck.look_at(pos, target, SIZE, SIZE)
    axis = np.eye(3)[rng.integers(3)] * rng.choice([-1.0, 1.0])
    face = np.abs(vertices.astype(np.float64) @ axis).max() if len(vertices) else tetmesh.EXTENT
    d = rng.uniform(*(NEAR_DEPTH_CLOSER if closer else NEAR_DEPTH))
    inplane = 1 - np.abs(axis)
    pos = axis * (face + d) + rng.uniform(-0.8, 0.8, 3) * inplane
    tilt = rng.normal(size=3) * inplane
    tilt *= rng.uniform(0, 0.4 * d) / max(np.linalg.norm(tilt), 1e-12)
    return gradcheck.look_at(pos, pos - axis + tilt, SIZE, SIZE)


def frame_pose(rng, k: int) -> dict:
    pos = gradcheck.sphere_pose(rng, gradcheck.LEGO_RADIUS, (0.05, 1.3))
    kind = k % 6
    if kind in (0, 1):
        w, h = (400, 300) if kind == 0 else (320, 400)
        return gradcheck.look_at(pos, [0, 0, 0], w, h)
    if kind in (2, 3):
        cam = gradcheck.look_at(pos, [0, 0, 0], SIZE, SIZE)
        sign = 1.0 if kind == 2 else -1.0
        cam["K"][0][2] += sign * 0.15 * SIZE
        cam["K"][1][2] -= sign * 0.15 * SIZE
        return cam
    return gradcheck.look_at(pos, [0, 0, 0], SIZE, SIZE, angle=1.2 if kind == 4 else 0.35)


def draw_poses(rng, vertices: np.ndarray, tets: np.ndarray, counts: dict, capped: bool = True) -> dict:
    """{"poses": [(class, camera, pairs)], "cap": pairs or None, "redraws": n}. Ring poses first: their
    median sets the cap for the rest."""
    poses, redraws = [], 0

    def ok(cam, cap):
        if min_depth(vertices, cam) <= MIN_DEPTH:
            return None
        pairs = candidate_pairs(vertices, tets, cam)
        return pairs if cap is None or pairs <= cap else None

    for _ in range(counts["ring"]):
        cam = ring_pose(rng)
        poses.append(("ring", cam, candidate_pairs(vertices, tets, cam)))
    cap = PAIR_FACTOR * float(np.median([p for _, _, p in poses])) if capped and poses else None
    close = counts["near"] - counts["near"] // 3
    makers = [("near", lambda k: near_pose(rng, vertices, grazing=k >= close, closer=k < (close + 1) // 2)),
              ("frame", lambda k: frame_pose(rng, k))]
    for cls, make in makers:
        for k in range(counts[cls]):
            for _ in range(REDRAWS):
                cam = make(k)
                pairs = ok(cam, cap)
                if pairs is not None:
                    break
                redraws += 1
            else:
                raise RuntimeError(f"no {cls} pose within {REDRAWS} draws (cap {cap})")
            poses.append((cls, cam, pairs))
    return {"poses": poses, "cap": cap, "redraws": redraws}


def write_cases(inputs: Path, seed: int, lego_mesh: Path, quick: bool = False, fitted: Path | None = None) -> dict:
    rng = np.random.default_rng(seed)
    inputs.mkdir()
    for d in ("meshes", "params"):
        (inputs / d).mkdir()
    shutil.copyfile(lego_mesh, inputs / "meshes" / "lego.npz")
    mesh = tetmesh.load(inputs / "meshes" / "lego.npz")
    drawn = draw_poses(rng, mesh.vertices, mesh.tets, QUICK_POSES if quick else POSES)
    sets = {"a": gradcheck.sample_params(rng, mesh.vertices, mesh.tets)}
    if fitted is not None:
        import tetloop
        arrays, meta = tetloop.load_model(fitted)
        if meta.get("mesh_sha256") != mesh.meta["sha256"] or "sh" not in arrays:
            raise ValueError(f"{fitted} is not a tet-layout model of the lego mesh")
        sets["b"] = {"density": arrays["density"] + rng.normal(0, 0.05, arrays["density"].shape),
                     "sh": arrays["sh"] + rng.normal(0, 0.01, arrays["sh"].shape)}
    else:  # two sets always, so that an image cached across a change of params is caught
        sets["b"] = gradcheck.sample_params(rng, mesh.vertices, mesh.tets)
    for name, params in sets.items():
        np.savez(inputs / "params" / f"{name}.npz", density=params["density"], sh=params["sh"])
    cases = {"seed": seed, "meshes": {"lego": "meshes/lego.npz"}, "cap": drawn["cap"], "redraws": drawn["redraws"],
             "poses": [], "jobs": []}
    counter = {c: 0 for c in CLASSES}
    for cls, cam, pairs in drawn["poses"]:
        pid = f"{cls}-{counter[cls]}"
        counter[cls] += 1
        cases["poses"].append({"id": pid, "class": cls, "size": [cam["width"], cam["height"]],
                               "K": [cam["K"][0][0], cam["K"][0][2], cam["K"][1][2]], "pairs": pairs,
                               "min_depth": min_depth(mesh.vertices, cam)})
        for name in sets:  # interleaved: every set at this pose before the next pose
            cases["jobs"].append({"id": f"{pid}-{name}", "class": cls, "mesh": "lego", "camera": cam,
                                  "params": f"params/{name}.npz", "cotangent": None, "target": None})
    (inputs / "cases.json").write_text(json.dumps(cases) + "\n")
    return cases


# --- the check ----------------------------------------------------------------------------------------

def forward_spec(work: Path, name: str, renderer: str, dtype: str, device: str, variants: list,
                 compare_to: Path | None = None) -> dict:
    spec = {"inputs": str(work / "inputs"), "out": str(work / name), "renderer": renderer, "dtype": dtype,
            "device": device, "variants": variants, "forward": True}
    if compare_to is not None:
        spec["compare_to"] = str(compare_to)
    return spec


def check(candidate: Path, build_dir: Path, frozen: Path, quick: bool = False, seed: int | None = None,
          device: str = "cuda", confine=landlock.confine, python: str = sys.executable, nvml=None,
          workdir: Path | None = None) -> dict:
    replay = seed is not None
    seed = seed if replay else int.from_bytes(os.urandom(8), "little") >> 1
    report = {"check": "renderdiff", "seed": seed, "replay": replay, "quick": quick, "device": device}

    def failed(reason: str) -> dict:
        return {**report, "reason": reason, "passed": False}

    try:
        tolerances = json.loads((frozen / "freeze.json").read_text())["renderdiff"]["tolerances"]
    except (OSError, KeyError, ValueError) as e:
        return failed(f"no renderdiff tolerances frozen in {frozen}/freeze.json: {e}")
    report["freeze_sha256"] = refcommon.file_sha256(frozen / "freeze.json")
    try:
        import build
        build.verify(build_dir, candidate)
    except (OSError, ValueError, KeyError) as e:
        return failed(f"the build does not match the candidate: {e}")
    lego_mesh = frozen / "meshes" / "lego.npz"
    problem = gradcheck.lego_mesh_ok(lego_mesh)
    if problem:
        return failed(problem)
    fitted = refcommon.frozen_model(frozen, "lego")
    work = Path(tempfile.mkdtemp(prefix="renderdiff-", dir=workdir))
    try:
        cases = write_cases(work / "inputs", seed, lego_mesh, quick, fitted if fitted.exists() else None)
        report.update(poses=cases["poses"], pair_cap=cases["cap"], redraws=cases["redraws"])
        nvml = nvml if nvml is not None else gradcheck.open_nvml(device)
        runs = {}
        runs["candidate"] = gradcheck.run_child(
            forward_spec(work, "candidate", str(build_dir.resolve()), "float32", device, [{"name": "candidate"}]),
            [work / "inputs", build_dir.resolve()], work / "candidate", work / "candidate.log", device,
            gradcheck.TIME_LIMIT, confine, python, nvml)
        report["children"] = runs
        problem = gradcheck.child_failure("candidate", runs["candidate"], work / "candidate.log")
        if problem:
            return failed(problem)
        runs["truth"] = gradcheck.run_child(
            forward_spec(work, "truth", "tetref", "float64", device,
                         [{"name": "truth", "chunk_rows": gradcheck.TRUTH_CHUNK_ROWS}]),
            [work / "inputs"], work / "truth", work / "truth.log", device, gradcheck.TIME_LIMIT, confine, python, nvml)
        problem = gradcheck.child_failure("truth", runs["truth"], work / "truth.log")
        if problem:
            return failed(problem)
        results = json.loads((work / "candidate" / "results.json").read_text())["candidate"]
        truth_results = json.loads((work / "truth" / "results.json").read_text())["truth"]
        frames, failures = {}, []
        for job in cases["jobs"]:
            jid = job["id"]
            if truth_results.get(jid, {}).get("error"):
                return failed(f"the truth failed on {jid}: {truth_results[jid]['error']}")
            rec = results.get(jid, {"error": "not run"})
            if rec.get("error"):
                found = [("render", rec["error"])]
            elif not rec.get("inputs_unchanged"):
                found = [("inputs", "the call changed its inputs")]
            else:
                with np.load(work / "candidate" / "candidate" / f"{jid}.npz") as z:
                    got = {k: z[k] for k in z.files}
                with np.load(work / "truth" / "truth" / f"{jid}.npz") as z:
                    want = {k: z[k] for k in z.files}
                m = compare_job(got, want)
                found = judge(m, tolerances[job["class"]])
                frames[jid] = {k: v for k, v in m["image"].items() if k != "dtype"}
            failures += [[jid, *f] for f in found]
        report.update(frames=frames, failures=failures[:50], failure_count=len(failures))
        if failures:
            return failed(f"{len(failures)} failures; the first: {failures[0]}")
        return {**report, "passed": True}
    except Exception as e:  # noqa: BLE001 - the gate needs a report, not a traceback
        return failed(f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --- calibration --------------------------------------------------------------------------------------

def calibration_variants() -> list:
    out = [v for v in gradcheck.calibration_variants() if v["kind"] != "fault"]
    return out + [{"name": f"fault-{n}", "kind": "fault", **spec} for n, spec in FAULTS.items()]


def tolerances_from(extremes: dict, cls: str) -> tuple:
    """(tolerances, findings) of a class from {"psnr": the worst (lowest), "max_abs", "bad_fraction":
    the largest} of the reference's float32 variants."""
    findings = []
    psnr = max(extremes["psnr"] - PSNR_MARGIN_DB, PSNR_FLOOR_MIN)
    if extremes["psnr"] < PSNR_FLOOR_MIN:
        findings.append(f"{cls}: the reference's own float32 psnr falls to {extremes['psnr']:.1f} dB, "
                        f"below the {PSNR_FLOOR_MIN:g} dB floor")
    tol = {"psnr": psnr}
    for k in ("max_abs", "bad_fraction"):
        t = MARGIN * extremes[k]
        if k == "bad_fraction":
            t = max(t, BAD_FRACTION_FLOOR)
        if extremes[k] > CEILINGS[k]:
            findings.append(f"{cls}: the reference's own float32 {k} reaches {extremes[k]:.3g}, "
                            f"above the ceiling {CEILINGS[k]:g}")
        tol[k] = min(t, CEILINGS[k])
    return tol, findings


def extremes_of(jobs: dict, classes: dict, cls: str) -> dict:
    out = {"psnr": math.inf, "max_abs": 0.0, "bad_fraction": 0.0}
    for jid, m in jobs.items():
        if classes[jid] != cls or "error" in m["image"]:
            continue
        im = m["image"]
        out = {"psnr": min(out["psnr"], im["psnr"]), "max_abs": max(out["max_abs"], im["max_abs"]),
               "bad_fraction": max(out["bad_fraction"], im["bad_fraction"])}
    return out


def ratios_of(jobs: dict, classes: dict, cls: str, tol: dict) -> dict:
    """{metric: the worst ratio over the class's frames}."""
    out = {}
    for jid, m in jobs.items():
        if classes[jid] != cls or "error" in m["image"]:
            continue
        for k in METRICS:
            out[k] = max(out.get(k, 0.0), ratio(k, m["image"][k], tol[k]))
    return out


def calibrate(mesh: Path, out: Path, seeds: int = 10, fitted: Path | None = None, device: str = "cuda",
              confine=landlock.confine, python: str = sys.executable, nvml=None, check_mesh: bool = True) -> dict:
    report = {"check": "renderdiff-calibration", "seeds": [], "margin_db": PSNR_MARGIN_DB,
              "psnr_floor_min": PSNR_FLOOR_MIN, "ceilings": CEILINGS, "bad_level": BAD_LEVEL,
              "fault_separation": gradcheck.FAULT_SEPARATION, "pair_factor": PAIR_FACTOR,
              # Set "b"'s fitted model, or null (as gradcheck's): freezepkg checks it is the frozen one.
              "fitted_sha256": refcommon.file_sha256(fitted) if fitted is not None else None}
    if out.exists():
        raise ValueError(f"{out} exists")
    if check_mesh:
        problem = gradcheck.lego_mesh_ok(mesh)
        if problem:
            raise ValueError(problem)
    out.mkdir(parents=True)
    nvml = nvml if nvml is not None else gradcheck.open_nvml(device)
    variants = calibration_variants()
    kinds = {v["name"]: v["kind"] for v in variants}
    per_seed, near = [], []
    for s in range(seeds):
        seed = int.from_bytes(os.urandom(8), "little") >> 1
        work = out / f"seed-{s}"
        try:
            work.mkdir()
            cases = write_cases(work / "inputs", seed, mesh, False, fitted)
            truth = gradcheck.run_child(
                forward_spec(work, "truth", "tetref", "float64", device,
                             [{"name": "truth", "chunk_rows": gradcheck.TRUTH_CHUNK_ROWS}]),
                [work / "inputs"], work / "truth", work / "truth.log", device, gradcheck.TIME_LIMIT, confine,
                python, nvml)
            problem = gradcheck.child_failure("truth", truth, work / "truth.log")
            if problem:
                raise RuntimeError(problem)
            ref = gradcheck.run_child(
                forward_spec(work, "variants", "tetref", "float32", device, variants, work / "truth"),
                [work / "inputs", work / "truth"], work / "variants", work / "variants.log", device,
                gradcheck.CALIBRATION_LIMIT, confine, python, nvml)
            problem = gradcheck.child_failure("variants", ref, work / "variants.log")
            if problem:
                raise RuntimeError(problem)
            metrics = json.loads((work / "variants" / "metrics.json").read_text())
            results = json.loads((work / "variants" / "results.json").read_text())
            errors = [(v, j, r["error"]) for v, jobs in results.items() for j, r in jobs.items() if r["error"]]
            if errors:
                raise RuntimeError(f"the reference failed: {errors[:3]}")
            truth_seconds = json.loads((work / "truth" / "results.json").read_text())["truth"]
            classes = {j["id"]: j["class"] for j in cases["jobs"]}
            per_seed.append((metrics, classes))
            for p in cases["poses"]:
                secs = [truth_seconds[j["id"]]["seconds"] for j in cases["jobs"] if j["id"].startswith(p["id"] + "-")]
                near.append({"seed": s, "pose": p["id"], "class": p["class"], "pairs": p["pairs"],
                             "pairs_over_cap": p["pairs"] / cases["cap"], "min_depth": p["min_depth"],
                             "truth_seconds": max(secs)})
            report["seeds"].append({"seed": seed, "truth": truth, "variants": ref, "cap": cases["cap"],
                                    "redraws": cases["redraws"]})
        finally:
            shutil.rmtree(work, ignore_errors=True)
    present = [c for c in CLASSES if any(c in cl.values() for _, cl in per_seed)]
    extremes, tolerances, findings, probes, faults = {}, {}, [], {}, {}
    for cls in present:
        ex = {"psnr": math.inf, "max_abs": 0.0, "bad_fraction": 0.0}
        for metrics, classes in per_seed:
            for name, jobs in metrics.items():
                if kinds[name] == "variant":
                    e = extremes_of(jobs, classes, cls)
                    ex = {"psnr": min(ex["psnr"], e["psnr"]), "max_abs": max(ex["max_abs"], e["max_abs"]),
                          "bad_fraction": max(ex["bad_fraction"], e["bad_fraction"])}
        extremes[cls] = ex
        tolerances[cls], found = tolerances_from(ex, cls)
        findings += found
    for name, kind in kinds.items():
        if kind == "probe":
            probes[name] = {}
            for cls in present:
                worst = {}
                for metrics, classes in per_seed:
                    for k, v in ratios_of(metrics[name], classes, cls, tolerances[cls]).items():
                        worst[k] = max(worst.get(k, 0.0), v)
                probes[name][cls] = {"worst_ratio": worst, "passes": all(v <= 1.0 for v in worst.values())}
        elif kind == "fault":
            faults[name] = {}
            for cls in present:
                best, table = [], {}
                for metrics, classes in per_seed:
                    r = ratios_of(metrics[name], classes, cls, tolerances[cls])
                    key = max(r, key=r.get)
                    best.append((r[key], key))
                    for k, v in r.items():
                        table[k] = min(table.get(k, math.inf), v)
                low = min(best)
                faults[name][cls] = {"separation": low[0], "by": low[1],
                                     "enough": low[0] >= gradcheck.FAULT_SEPARATION, "per_metric": table}
    report.update(extremes=extremes, tolerances=tolerances, findings=findings, probes=probes, faults=faults,
                  poses=near, proposed={"renderdiff": {"tolerances": tolerances, "bad_level": BAD_LEVEL}})
    (out / "calibration.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate")
    ap.add_argument("--build")
    ap.add_argument("--scene", choices=("lego",), default="lego")
    ap.add_argument("--frozen")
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
        report = calibrate(Path(args.mesh), Path(args.out), args.seeds, Path(args.fitted) if args.fitted else None,
                           args.device)
        print(json.dumps({k: report[k] for k in ("tolerances", "findings", "probes", "faults")}, indent=1))
        return 0
    if not (args.candidate and args.build and args.frozen):
        ap.error("the check needs --candidate, --build and --frozen")
    if args.seed is not None and args.report:
        print("renderdiff: --seed replays a recorded seed by hand; the gate's form (--report) always draws fresh",
              file=sys.stderr)
        return 2
    refcommon.stderr_to_log(args.report)
    report = check(Path(args.candidate), Path(args.build), Path(args.frozen), args.quick, args.seed, args.device)
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
