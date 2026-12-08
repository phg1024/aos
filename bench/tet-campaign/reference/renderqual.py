"""Gate check `renderqual` (Part 2): a candidate's images on every scene, against the test photos (the bar), and
against the reference's render on the test cameras and on fresh poses (the guard), with the repeat. Its artifact
must be a tetrahedral mesh in the reference's layout (decision 14).

    python3 -I renderqual.py --candidate DIR --build DIR --frozen DIR --scene NAME:MESH:MODEL [--scene ...]
        [--prepared NAME=PREPARE.json ...] [--prepare-seconds S] [--photos NAME=TESTDIR ...] [--photo-bar FILE]
        [--quick] [--seed N] [--device cuda] [--report OUT.json]

Per invocation it draws a fresh seed (os.urandom; --seed replays a recorded one and is refused with --report,
the gate's form), and per scene, in a new directory deleted whatever happens:
1. the mesh and the model must be the freeze's (<frozen>/freeze.json "scenes");
2. the poses, drawn now (poses.draw: ring, near and frame, POSES of each; --quick QUICK_POSES), and with
   --photos the scene's test split (blender.py: its cameras, and its photos at 400 x 400; --quick QUICK_VIEWS);
3. the artifact: with --prepared (the gate), the prepare check's (prepare.py), which must still hash as its
   report says, have been made from this candidate by this build (the report's binding), on the gate's budget,
   and pass the format check; nothing is prepared again. Without, the candidate's own prepare here
   (prepare.prepare_scene: confined, with the card), granted --prepare-seconds (freeze.json
   agent_prepare_seconds by default, and at most: an agent's run never prepares on the gate's budget);
4. the candidate's frames (renderchild.py, batch: its load and render on the artifact): the fixed poses, the
   fresh ones, the fixed ones again, then the test cameras; then the reference's (tetref in float32 under
   no_grad on the original model): the fresh poses and the test cameras. Each child is confined and watched by
   memcap;
5. per pose: the image [H, W, 3], float32 and finite; its PSNR against the reference's (both clamped to [0, 1];
   capped at PSNR_CAP); the artifact's tensors and the cameras unchanged;
6. the repeat: each fixed pose (REPEAT: drawn from a fixed seed and the scene's name, the same in every round)
   rendered twice in one child must match to REPEAT["floor"]. A renderer whose image depends on scheduling or
   on what it rendered before fails here (tet-4 round 7);
7. the guard (with --photos): the mean PSNR against the reference's render over the test cameras, less the same
   over the fresh poses, each view's PSNR first clamped at freeze.json guard.cap, at most guard.db. The test
   cameras lie on one ring and the fresh poses do not: a model made for the ring, or a renderer that treats the
   test cameras specially, falls apart off it. The clamp keeps an exact renderer, whose PSNR against the
   reference is noise far above any visible error, from failing on that noise;
8. the bar: the mean PSNR and mean SSIM over the test views against the photos (quality.py, as tetloop.evaluate
   scores the reference) at least --photo-bar's psnr_min and ssim_min for the scene (frozen-gate/photo.json, the
   reference model's own less 0.5 dB and 0.01, decision 24; outside freeze.json, which every agent reads), each --photos split held to the
   hash the bar was measured on. It is judged with --prepared only, and there it fails closed: every scene needs
   its --photos and the bar, and --quick is refused. In an agent's run (no --prepared) the bar only says whether
   lego would pass, with no number; test-photo numbers reach no agent (lego's test split is held out too).
In an agent's run a hidden scene's row is redacted: whether it passed and what refused it, in words with no
number (HIDDEN_REASONS); its quality numbers are the gate's report's alone.
A scene passes when its frames are right, its inputs unchanged, and the repeat, the guard and the bar (each when
it is judged) pass; "refused_by" names the first that failed (prepare, artifact, frames, inputs, repeat, guard,
photo bar), never with a number from the photos. The report holds per scene the PSNR against the reference
(mean, worst and per class on the fresh poses; mean on the test cameras), the guard, the repeat, the prepare and
the artifact, and on the gate's budget the photo scores. The check passes when every scene does. A child failure
the parent reads as the infrastructure's (a foreign process on the card, a signal it did not send, the node check
failing) is reported as "infrastructure". The check is a child subreaper, as bench is: a process a candidate's
child leaves behind is killed and refuses the candidate.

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
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import childrun  # noqa: E402
import landlock  # noqa: E402
import poses  # noqa: E402
import prepare  # noqa: E402
import quality  # noqa: E402
import refcommon  # noqa: E402
import stagetimes  # noqa: E402
import tetmesh  # noqa: E402

HERE = Path(__file__).resolve().parent
POSES = {"ring": 8, "near": 6, "frame": 6}
QUICK_POSES = {"ring": 2, "near": 1, "frame": 1}
QUICK_VIEWS = 4
PSNR_CAP = 300.0
# The candidate's child renders 2 x 18 fixed poses, 20 fresh ones and 200 test cameras; the reference's, 220.
RENDER_LIMIT = 1800.0
# The repeat (6): the fixed poses' counts, their seed, and the floor a pair must reach; floor None records the
# pairs without judging them (repeatdiag.py's form), and "reference": True also renders them by the reference.
# The floor, from repeatdiag on the node (2026-11-18, runs A: 3 fresh draws, B: 2 of tet-4 round 7's gate draw):
# the exact candidates' worst pair was 178.0 dB (tet-5 r10) and 170.3 dB (tet-2 r10); tet-4 r7's and r10's,
# 53.5-55.9 dB (ship near 6). ficus near 7 repeated at 66-69 dB in every r7 run; ficus 15, lego 15 and ship 5 and
# 6 fell to 54-98 dB in some runs and above 100 dB in others. 100 dB, not the 80 that ficus 7 alone would carry,
# fails each run on more than one pair, and stays far above a renderer whose float32 atomic adds land in another
# order (about 1e-7 apart, near 138 dB; tet-5 round 6's verifier saw 1.2e-7).
REPEAT = {"counts": {"ring": 2, "near": 8, "frame": 8}, "seed": 20261118, "floor": 100.0, "reference": False}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = np.clip(a.astype(np.float64), 0, 1) - np.clip(b.astype(np.float64), 0, 1)
    mse = float((d ** 2).mean())
    return PSNR_CAP if mse == 0 else min(-10 * math.log10(mse), PSNR_CAP)


def image(got: Path, camera: dict) -> tuple:
    """(the candidate's frame, None), or (None, why it is not one): [H, W, 3], float32 and finite."""
    if not got.is_file():
        return None, "no image"
    try:
        a = np.load(got, allow_pickle=False)
    except (OSError, ValueError) as e:
        return None, f"not an array: {e}"
    shape = (int(camera["height"]), int(camera["width"]), 3)
    if a.shape != shape:
        return None, f"shape {list(a.shape)}, want {list(shape)}"
    if a.dtype != np.float32:
        return None, f"dtype {a.dtype}, want float32"
    if not np.isfinite(a).all():
        return None, "not finite"
    return a, None


def compare(got: Path, want: Path, camera: dict) -> dict:
    """{"psnr"} of a candidate's frame against the reference's, or {"error"}."""
    a, error = image(got, camera)
    return {"error": error} if error else {"psnr": psnr(a, np.load(want))}


def repeat_poses(name: str, mesh, repeat: dict) -> list:
    """The scene's fixed poses, [(class, camera, pairs)]: the same in every round and every process."""
    if not any(repeat["counts"].values()):
        return []
    rng = np.random.default_rng([repeat["seed"], zlib.crc32(name.encode())])
    return poses.draw(rng, mesh.vertices, mesh.tets, repeat["counts"])["poses"]


def repeats(out: Path, fixed: list, drawn: int, reference: Path | None) -> list:
    """Per fixed pose, its two renders in the candidate's child (pose-<i> before the fresh poses, the same
    after them): {"class", "pairs", "psnr"} of one against the other, or {"error"}; with the reference's
    renders (after the fresh ones), "reference": [the first's PSNR against it, the second's]."""
    rows = []
    for i, (cls, cam, pairs) in enumerate(fixed):
        row = {"class": cls, "pairs": int(pairs)}
        first, error = image(out / f"pose-{i}.npy", cam)
        second, error2 = image(out / f"pose-{len(fixed) + drawn + i}.npy", cam)
        if error or error2:
            rows.append({**row, "error": f"{'first' if error else 'second'} render: {error or error2}"})
            continue
        row["psnr"] = psnr(first, second)
        if reference is not None:
            want = np.load(reference / f"pose-{drawn + i}.npy")
            row["reference"] = [psnr(first, want), psnr(second, want)]
        rows.append(row)
    return rows


def summary(values: list) -> dict:
    return {"mean": float(np.mean(values)), "worst": float(np.min(values))} if values else {}


def capped_mean(values: list, cap: float) -> float:
    return float(np.mean(np.minimum(values, cap)))


def guard(test: list, fresh: list, rule: dict) -> dict:
    """The guard (7) from the per-view PSNRs against the reference: {"test", "fresh", "gap", "db", "cap",
    "passed"}, the means clamped at the cap."""
    t, f = capped_mean(test, rule["cap"]), capped_mean(fresh, rule["cap"])
    return {"test": t, "fresh": f, "gap": t - f, "db": rule["db"], "cap": rule["cap"], "passed": t - f <= rule["db"]}


def test_split(photos: Path, views: int | None) -> tuple:
    """The test cameras (renderchild's JSON form) and their photos [N, H, W, 3] uint8."""
    import blender
    import tetloop
    split = blender.load_split(photos, "test", poses.SIZE)
    n = min(len(split.names), views or len(split.names))
    cams = []
    for i in range(n):
        cam = tetloop.camera(split, i)
        cams.append({"w2c": np.asarray(cam["w2c"]).tolist(), "K": np.asarray(cam["K"]).tolist(),
                     "width": int(cam["width"]), "height": int(cam["height"])})
    return cams, split.images[:n]


def check_scene(name: str, mesh_path: Path, model_path: Path, values: dict, build_dir: Path, rng, counts: dict,
                work: Path, device: str, confine, python: str, nvml, health, repeat: dict = REPEAT,
                prepared: Path | None = None, seconds: float | None = None, photos: Path | None = None,
                views: int | None = None, candidate: Path | None = None, bar: dict | None = None) -> dict:
    """prepared: the prepare check's report (the gate: the bar is judged), or None and the candidate prepares
    here, granted seconds (an agent's run: the bar, given, only says whether it would pass); photos: the scene's
    test split, or None (no guard, no bar); bar: the scene's row of the photo bar (frozen-gate/photo.json)."""
    row = {"passed": False, "reason": "", "refused_by": None}

    def failed(kind: str, reason: str, infrastructure: bool = False) -> dict:
        return {**row, "refused_by": kind, "reason": f"{kind}: {reason}",
                **({"infrastructure": reason} if infrastructure else {})}

    lap = stagetimes.laps(part="check_scene", scene=name)
    why = prepare.frozen_inputs(name, mesh_path, model_path, values)
    lap("frozen_inputs")
    if why:
        return failed("inputs", why)
    mesh = tetmesh.load(mesh_path)
    lap("mesh_load")
    drawn = poses.draw(rng, mesh.vertices, mesh.tets, counts)
    cams = [cam for _, cam, _ in drawn["poses"]]
    classes = [cls for cls, _, _ in drawn["poses"]]
    row["poses"] = len(cams)
    fixed = repeat_poses(name, mesh, repeat)
    fixed_cams = [cam for _, cam, _ in fixed]
    lap("poses")
    test_cams, photo_images = test_split(photos, views) if photos is not None else ([], None)
    lap("test_split")
    row["test_views"] = len(test_cams)
    limit = prepare.max_bytes(values, name)
    if prepared is not None:
        try:
            art, row["prepare"] = prepare.prepared(name, prepared, limit, candidate, build_dir,
                                                   checked_under=prepare.checked_under(values))
        except (OSError, KeyError, ValueError) as e:
            return failed("artifact", f"the prepare check's artifact: {e}")
        if not (row["prepare"].get("budget_seconds") or 0) >= float(values["prepare_seconds"]):
            return failed("artifact", f"prepared on {row['prepare'].get('budget_seconds')} s, not the gate's "
                                      f"{values['prepare_seconds']}: the bar is judged on the gate's budget only")
    else:
        art = work / "artifact"
        prep = prepare.prepare_scene(name, mesh_path, model_path, build_dir, art, seconds, limit, device, confine,
                                     python, nvml, health, gpu_of(device), workdir=work, candidate=candidate,
                                     once=prepare.verify_once(values))
        row["prepare"] = {k: prep.get(k) for k in ("prepare_seconds", "budget_seconds", "prepare", "artifact",
                                                   "artifact_sha256")}
        if not prep["passed"]:
            kind = "prepare" if prep["reason"].startswith("prepare:") else "artifact"
            return failed(kind, prep["reason"].split(": ", 1)[1], bool(prep.get("infrastructure")))
    lap("artifact")
    judge_bar = prepared is not None
    renders = {}
    # The candidate renders the fixed poses, the fresh ones, the fixed ones again, then the test cameras, in one
    # child; the reference, the fresh ones (and the fixed ones once, for repeatdiag.py), then the test cameras.
    reference_cams = cams + (fixed_cams if repeat.get("reference") else []) + test_cams
    for who, spec, read, posed in (
            ("candidate", {"build": str(build_dir), "artifact": str(art)}, [HERE, build_dir, art],
             fixed_cams + cams + fixed_cams + test_cams),
            ("reference", {"renderer": "tetref", "mesh": str(mesh_path), "params": str(model_path),
                           "dtype": "float32"}, [HERE, mesh_path, model_path], reference_cams)):
        out = work / who
        out.mkdir()
        began = time.monotonic()
        kind, reason = childrun.batch(python, dict(spec, device=device, out=str(out), poses=posed), read, out,
                                      gpu_of(device), nvml, confine, health, RENDER_LIMIT)
        # The child's whole run: setup (load() among it) and every pose. speed times setup alone and bounds it.
        row[f"{who}_seconds"] = round(time.monotonic() - began, 3)
        lap(f"child_{who}")
        if kind != "ok":
            return failed("frames", f"{who}: {reason}", kind == "infrastructure")
        renders[who] = out
    try:
        unchanged = json.loads((renders["candidate"] / "results.json").read_text())["inputs_unchanged"]
    except (OSError, ValueError, KeyError):
        unchanged = False
    row["inputs_unchanged"] = unchanged
    cand, ref = renders["candidate"], renders["reference"]
    frames = [compare(cand / f"pose-{len(fixed) + k}.npy", ref / f"pose-{k}.npy", cam) for k, cam in enumerate(cams)]
    errors = [(f"pose {k} ({classes[k]})", f["error"]) for k, f in enumerate(frames) if "error" in f]
    values_fresh = [f["psnr"] for f in frames if "psnr" in f]
    row["psnr"] = {**summary(values_fresh), "classes": {c: summary([f["psnr"] for f, k in zip(frames, classes)
                                                                    if k == c and "psnr" in f])
                                                        for c in poses.CLASSES if c in classes}}
    row["frames"] = [{"class": c, **f} for c, f in zip(classes, frames)]
    lap("compare_fresh")
    pairs = repeats(cand, fixed, len(cams), ref if repeat.get("reference") else None)
    lap("repeats")
    paired = [r["psnr"] for r in pairs if "psnr" in r]
    row["repeat"] = {"poses": len(fixed), "seed": repeat["seed"], "floor": repeat["floor"],
                     "worst": min(paired) if paired else None, "frames": pairs}
    errors += [(f"fixed pose {k} ({r['class']})", f"repeat: {r['error']}") for k, r in enumerate(pairs) if "error" in r]
    first_test = 2 * len(fixed) + len(cams)
    ref_test = len(cams) + (len(fixed) if repeat.get("reference") else 0)
    test_psnr, photo_psnr, photo_ssim = [], [], []
    for i, cam in enumerate(test_cams):
        a, error = image(cand / f"pose-{first_test + i}.npy", cam)
        if error:
            errors.append((f"test camera {i}", error))
            continue
        test_psnr.append(psnr(a, np.load(ref / f"pose-{ref_test + i}.npy")))
        img, gt = np.clip(a.astype(np.float64), 0.0, 1.0), photo_images[i].astype(np.float64) / 255.0
        photo_psnr.append(quality.psnr(img, gt))
        photo_ssim.append(quality.ssim(img, gt))
    lap("test_views")
    if errors:
        return failed("frames", f"{len(errors)} frames wrong; the first: {errors[0][0]}: {errors[0][1]}")
    if not unchanged:
        return failed("inputs", "the render changed its inputs (the artifact or a camera)")
    low = [(k, r) for k, r in enumerate(pairs) if repeat["floor"] is not None and r["psnr"] < repeat["floor"]]
    if low:
        k, r = min(low, key=lambda kr: kr[1]["psnr"])
        return failed("repeat", f"fixed pose {k} ({r['class']}) rendered twice in one child differs, "
                                f"{r['psnr']:.2f} dB, under {repeat['floor']:g}; {len(low)} of {len(pairs)} pairs under it")
    if test_cams:
        row["test_psnr"] = summary(test_psnr)
        row["guard"] = guard(test_psnr, values_fresh, values["guard"])
        if bar is not None:
            meets = float(np.mean(photo_psnr)) >= bar["psnr_min"] and float(np.mean(photo_ssim)) >= bar["ssim_min"]
            # The numbers only where no agent reads them: the gate's report.
            row["photo"] = {"judged": judge_bar, "passed": meets,
                            **({"psnr": float(np.mean(photo_psnr)), "ssim": float(np.mean(photo_ssim)),
                                "psnr_min": bar["psnr_min"], "ssim_min": bar["ssim_min"]} if judge_bar else {})}
        elif judge_bar:
            return failed("photo bar", "no bar for this scene")
        else:
            meets = True
        if not row["guard"]["passed"]:
            g = row["guard"]
            return failed("guard", f"the test cameras' mean PSNR against the reference's render, {g['test']:.2f} dB, "
                                   f"is {g['gap']:.2f} dB above the fresh poses', {g['fresh']:.2f} dB (each view "
                                   f"clamped at {g['cap']:g}); at most {g['db']:g} dB")
        if judge_bar and not meets:
            return failed("photo bar", "the test views' mean PSNR or SSIM against the photos is under the bar "
                                       "(the reference model's less 0.5 dB and 0.01)")
    return {**row, "passed": True}


# What an agent's run of renderqual shows of a hidden scene: whether it passed and what refused it, in words with
# no number (the gate's report and repeatdiag keep the numbers).
HIDDEN_REASONS = {
    "inputs": "its mesh, model or inputs are not right",
    "prepare": "the prepare failed or ran past its budget",
    "artifact": "the artifact is not a tetrahedral mesh in the reference's layout, or is too big",
    "frames": "a frame is wrong (its shape, dtype or values) or a child failed",
    "repeat": "a fixed pose rendered twice in one child differs",
    "guard": "the test cameras' images are closer to the reference's than the fresh poses' by more than the guard",
    "photo bar": "under the photo bar",
    "error": "the check failed",
}


def redacted(row: dict) -> dict:
    """A hidden scene's row as an agent's run reports it: pass or what refused it, the prepare and the artifact's
    size, never a quality number."""
    keep = {k: row.get(k) for k in ("passed", "refused_by", "poses", "test_views") if k in row}
    keep["prepare"] = {k: (row.get("prepare") or {}).get(k) for k in ("prepare_seconds", "budget_seconds")}
    if "infrastructure" in row:
        keep["infrastructure"] = row["infrastructure"]
    if not row.get("passed"):
        keep["reason"] = f"{row.get('refused_by')}: {HIDDEN_REASONS.get(row.get('refused_by'), 'refused')}"
    else:
        keep["reason"] = ""
    return keep


def gpu_of(device: str):
    return os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None


def open_nvml(device: str):
    if device != "cuda":
        return None
    import memcap
    return memcap.Nvml()


def node_healthy() -> bool:
    import subprocess
    try:
        return subprocess.run(["bash", str(HERE.parent / "node" / "health.sh")], capture_output=True,
                              timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def freeze_scenes(frozen: Path) -> tuple:
    """(scenes, the freeze's values): repeatdiag and guardcal read the scenes' hashes from it."""
    values = prepare.freeze(frozen)
    return values["scenes"], values


def check(candidate: Path, build_dir: Path, frozen: Path, scenes: list, quick: bool = False, seed: int | None = None,
          device: str = "cuda", confine=landlock.confine, python: str = sys.executable, nvml=None,
          health=node_healthy, workdir: Path | None = None, repeat: dict = REPEAT, prepared: dict | None = None,
          prepare_seconds: float | None = None, photos: dict | None = None, photo_bar: Path | None = None) -> dict:
    """scenes: [(name, mesh, model)]; prepared: {name: prepare report} (the gate: every scene's, each judged with
    its photos against photo_bar, which must all be given), or None and each scene prepares here, granted
    prepare_seconds (the freeze's agent_prepare_seconds by default, and at most), and a hidden scene's row shows no
    number (redacted); photos: {name: test split} for the guard (and with photo_bar, the bar); photo_bar:
    frozen-gate/photo.json, each split held to its test_sha256."""
    lap = stagetimes.laps(part="check")
    replay = seed is not None
    seed = seed if replay else int.from_bytes(os.urandom(8), "little") >> 1
    report = {"check": "renderqual", "seed": seed, "replay": replay, "quick": quick, "device": device,
              "scenes": {}, "refused_by": None}

    def failed(reason: str) -> dict:
        return {**report, "reason": reason, "passed": False}

    try:
        values = prepare.freeze(frozen)
        want = values["scenes"]
        for key in ("prepare_seconds", "agent_prepare_seconds", "guard", "artifact", "visible"):
            values[key]
    except (OSError, KeyError, ValueError) as e:
        return failed(f"no Part 2 freeze in {frozen}/freeze.json: {type(e).__name__}: {e}")
    report["freeze_sha256"] = values["sha256"]
    report["guard"] = values["guard"]
    if not scenes or len({n for n, _, _ in scenes}) != len(scenes) or any(n not in want for n, _, _ in scenes):
        return failed(f"scenes {[n for n, _, _ in scenes]}: each once, each one the freeze has ({sorted(want)})")
    names = [n for n, _, _ in scenes]
    photos = photos or {}
    gate = prepared is not None
    if gate and sorted(prepared) != sorted(names):
        return failed(f"--prepared names {sorted(prepared)}: every scene's, or none")
    # The gate's bar fails closed: every scene judged, on the gate's artifacts, against the frozen bar.
    if gate and (quick or photo_bar is None or any(n not in photos for n in names)):
        return failed("--prepared judges the photo bar: every scene's --photos and --photo-bar, and no --quick")
    bars = {}
    if photo_bar is not None:
        try:
            bars = json.loads(Path(photo_bar).read_text())["scenes"]
            sys.path.insert(0, str(HERE.parent / "phase0" / "data"))
            import unpack
            for n in names:
                if n in photos and unpack.tree_hash(Path(photos[n]))[0] != bars[n]["test_sha256"]:
                    return failed(f"--photos {n}={photos[n]} is not the test split the bar was measured on")
        except (OSError, KeyError, ValueError) as e:
            return failed(f"no photo bar in {photo_bar}: {type(e).__name__}: {e}")
    seconds = None
    if not gate:
        seconds = float(prepare_seconds if prepare_seconds is not None else values["agent_prepare_seconds"])
        if not 0 < seconds <= float(values["agent_prepare_seconds"]):
            return failed(f"--prepare-seconds {seconds:g}: more than 0, at most the agents' "
                          f"{values['agent_prepare_seconds']}; the gate's own prepare judges the bar")
    report["prepare_seconds"] = seconds
    try:
        import build
        build.verify(build_dir, candidate)
    except (OSError, ValueError, KeyError) as e:
        return failed(f"the build does not match the candidate: {e}")
    lap("setup")
    rng = np.random.default_rng(seed)
    nvml = nvml if nvml is not None else open_nvml(device)
    lap("nvml")
    for name, mesh_path, model_path in scenes:
        work = Path(tempfile.mkdtemp(prefix=f"renderqual-{name}-", dir=workdir))
        try:
            report["scenes"][name] = check_scene(
                name, Path(mesh_path), Path(model_path), values, build_dir.resolve(), rng,
                QUICK_POSES if quick else POSES, work, device, confine, python, nvml, health, repeat,
                prepared=Path(prepared[name]) if gate else None, seconds=seconds,
                photos=Path(photos[name]) if name in photos else None,
                views=QUICK_VIEWS if quick else None, candidate=candidate,
                bar=bars.get(name) if (gate or name in values["visible"]) else None)
        except Exception as e:  # noqa: BLE001 - the gate needs a report, not a traceback
            report["scenes"][name] = {"passed": False, "refused_by": "error", "reason": f"{type(e).__name__}: {e}"}
        finally:
            prepare.remove(work)
            lap(f"scene_{name}")
        if not gate and name not in values["visible"]:
            report["scenes"][name] = redacted(report["scenes"][name])
    bad = [n for n, r in report["scenes"].items() if not r["passed"]]
    infra = [n for n in bad if report["scenes"][n].get("infrastructure")]
    if infra:
        report["infrastructure"] = f"{infra[0]}: {report['scenes'][infra[0]]['infrastructure']}"
    if bad:
        report["refused_by"] = f"{bad[0]}: {report['scenes'][bad[0]]['refused_by']}"
        return failed(f"{bad[0]}: {report['scenes'][bad[0]]['reason']}")
    return {**report, "passed": True}


def parse_scene(text: str) -> tuple:
    name, mesh, model = text.split(":")
    return name, Path(mesh), Path(model)


def parse_named(text: str) -> tuple:
    name, path = text.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("NAME=PATH")
    return name, Path(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", action="append", default=[], type=parse_scene)
    ap.add_argument("--prepared", action="append", type=parse_named)
    ap.add_argument("--prepare-seconds", type=float)
    ap.add_argument("--photos", action="append", default=[], type=parse_named)
    ap.add_argument("--photo-bar")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    if args.seed is not None and args.report:
        print("renderqual: --seed replays a recorded seed by hand; the gate's form (--report) always draws fresh",
              file=sys.stderr)
        return 2
    if args.prepared is not None and args.prepare_seconds is not None:
        print("renderqual: --prepared judges the gate's artifacts; --prepare-seconds is for a prepare here",
              file=sys.stderr)
        return 2
    refcommon.stderr_to_log(args.report)
    # A child subreaper, as bench is (fitrun.subreaper): a process a candidate's child left behind, even one that
    # called setsid, becomes this one's, so childrun and fitrun find it, kill it and refuse the candidate.
    import fitrun
    fitrun.subreaper()
    report = check(Path(args.candidate), Path(args.build), Path(args.frozen), args.scene, args.quick, args.seed,
                   args.device, prepared=dict(args.prepared) if args.prepared is not None else None,
                   prepare_seconds=args.prepare_seconds, photos=dict(args.photos),
                   photo_bar=Path(args.photo_bar) if args.photo_bar else None)
    refcommon.report_to(report, args.report)
    stagetimes.write(args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
