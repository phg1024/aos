"""Gate check `renderqual`: a candidate's images against the reference's, on every scene's fitted model, from
fresh poses (decision 12). Its artifact must be a tetrahedral mesh (decision 14).

    python3 -I renderqual.py --candidate DIR --build DIR --frozen DIR --scene NAME:MESH:MODEL [--scene ...]
        [--quick] [--seed N] [--device cuda] [--report OUT.json]

Per invocation it draws a fresh seed (os.urandom; --seed replays a recorded one and is refused with --report,
the gate's form), and per scene, in a new directory deleted whatever happens:
1. the mesh and the model must be the freeze's (<frozen>/freeze.json "scenes": the mesh's sha256 as
   tetmesh hashes it, the model file's sha256);
2. the poses, drawn now (poses.draw: ring, near and frame, POSES of each; --quick QUICK_POSES);
3. the candidate's prepare (childrun.prepare: confined, with the card, PREPARE_SECONDS at most), and its
   artifact checked (artifact.check against the freeze's mesh: Part 1 renders the reference's mesh);
4. the candidate's frames (renderchild.py, batch: its load and render on the artifact), then the
   reference's, tetref in float32 under no_grad on the original model, each confined and watched by memcap;
5. per pose: the image [H, W, 3], float32 and finite, and its PSNR against the reference's (both clamped to
   [0, 1], as scoring clamps them; capped at PSNR_CAP); the artifact's tensors and the cameras unchanged.
A scene passes when every pose's image is right, its mean PSNR is at least the freeze's psnr_mean_min (40 dB)
and its worst at least psnr_worst_min (35 dB). The report holds per scene the PSNR, mean and worst, overall
and per class, the prepare's seconds and the artifact's tet count, per-tet values and aux bytes. The check
passes when every scene does. A child failure the parent reads as the infrastructure's (a foreign process on
the card, a signal it did not send, the node check failing) is reported as "infrastructure". The check is a
child subreaper, as bench is: a process a candidate's child leaves behind is killed and refuses the candidate.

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
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import artifact  # noqa: E402
import childrun  # noqa: E402
import landlock  # noqa: E402
import poses  # noqa: E402
import refcommon  # noqa: E402
import tetmesh  # noqa: E402

HERE = Path(__file__).resolve().parent
POSES = {"ring": 8, "near": 6, "frame": 6}
QUICK_POSES = {"ring": 2, "near": 1, "frame": 1}
PSNR_CAP = 300.0
RENDER_LIMIT = 900.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = np.clip(a.astype(np.float64), 0, 1) - np.clip(b.astype(np.float64), 0, 1)
    mse = float((d ** 2).mean())
    return PSNR_CAP if mse == 0 else min(-10 * math.log10(mse), PSNR_CAP)


def compare(got: Path, want: Path, camera: dict) -> dict:
    """{"psnr"} of a candidate's frame against the reference's, or {"error"}."""
    if not got.is_file():
        return {"error": "no image"}
    try:
        a = np.load(got, allow_pickle=False)
    except (OSError, ValueError) as e:
        return {"error": f"not an array: {e}"}
    shape = (int(camera["height"]), int(camera["width"]), 3)
    if a.shape != shape:
        return {"error": f"shape {list(a.shape)}, want {list(shape)}"}
    if a.dtype != np.float32:
        return {"error": f"dtype {a.dtype}, want float32"}
    if not np.isfinite(a).all():
        return {"error": "not finite"}
    return {"psnr": psnr(a, np.load(want))}


def summary(values: list) -> dict:
    return {"mean": float(np.mean(values)), "worst": float(np.min(values))} if values else {}


def freeze_scenes(frozen: Path) -> tuple:
    freeze = json.loads((frozen / "freeze.json").read_text())
    return freeze["scenes"], freeze["quality"]


def check_scene(name: str, mesh_path: Path, model_path: Path, want: dict, quality: dict, build_dir: Path, rng,
                counts: dict, work: Path, device: str, confine, python: str, nvml, health) -> dict:
    row = {"passed": False, "reason": ""}

    def failed(reason: str, infrastructure: bool = False) -> dict:
        return {**row, "reason": reason, **({"infrastructure": reason} if infrastructure else {})}

    mesh = tetmesh.load(mesh_path)
    if mesh.meta["sha256"] != want.get("mesh_sha256"):
        return failed(f"{mesh_path} is mesh {mesh.meta['sha256'][:12]}, not the freeze's {name} mesh")
    if refcommon.file_sha256(model_path) != want.get("model_sha256"):
        return failed(f"{model_path} is not the freeze's {name} model")
    drawn = poses.draw(rng, mesh.vertices, mesh.tets, counts)
    cams = [cam for _, cam, _ in drawn["poses"]]
    classes = [cls for cls, _, _ in drawn["poses"]]
    row["poses"] = len(cams)
    prep = work / "prepare"
    prep.mkdir()
    (prep / "artifact").mkdir()
    run = childrun.prepare(python, {"build": str(build_dir), "mesh": str(mesh_path), "params": str(model_path),
                                    "device": device, "out": str(prep), "artifact": str(prep / "artifact")},
                           [HERE, build_dir, mesh_path, model_path], prep, gpu_of(device), nvml, confine)
    row["prepare"] = {k: run.get(k) for k in ("prepare_seconds", "status", "killed_by_parent", "seconds")}
    kind, reason = childrun.classify(run, health)
    if kind != "ok":
        return failed(f"prepare: {reason}", kind == "infrastructure")
    check = artifact.check(prep / "artifact", want["mesh_sha256"])
    row["artifact"] = {k: v for k, v in check.items() if k not in ("passed", "reason")}
    if not check["passed"]:
        return failed(f"artifact: {check['reason']}")
    renders = {}
    for who, spec, read in (
            ("candidate", {"build": str(build_dir), "artifact": str(prep / "artifact")},
             [HERE, build_dir, prep / "artifact"]),
            ("reference", {"renderer": "tetref", "mesh": str(mesh_path), "params": str(model_path),
                           "dtype": "float32"}, [HERE, mesh_path, model_path])):
        out = work / who
        out.mkdir()
        began = time.monotonic()
        kind, reason = childrun.batch(python, dict(spec, device=device, out=str(out), poses=cams), read, out,
                                      gpu_of(device), nvml, confine, health, RENDER_LIMIT)
        # The child's whole run: setup (load() among it) and every pose. speed times setup alone and bounds it.
        row[f"{who}_seconds"] = round(time.monotonic() - began, 3)
        if kind != "ok":
            return failed(f"{who} frames: {reason}", kind == "infrastructure")
        renders[who] = out
    try:
        unchanged = json.loads((renders["candidate"] / "results.json").read_text())["inputs_unchanged"]
    except (OSError, ValueError, KeyError):
        unchanged = False
    row["inputs_unchanged"] = unchanged
    frames = [compare(renders["candidate"] / f"pose-{k}.npy", renders["reference"] / f"pose-{k}.npy", cam)
              for k, cam in enumerate(cams)]
    errors = [(k, classes[k], f["error"]) for k, f in enumerate(frames) if "error" in f]
    values = [f["psnr"] for f in frames if "psnr" in f]
    row["psnr"] = {**summary(values), "classes": {c: summary([f["psnr"] for f, k in zip(frames, classes)
                                                              if k == c and "psnr" in f])
                                                   for c in poses.CLASSES if c in classes}}
    row["frames"] = [{"class": c, **f} for c, f in zip(classes, frames)]
    if errors:
        return failed(f"{len(errors)} frames wrong; the first: pose {errors[0][0]} ({errors[0][1]}): {errors[0][2]}")
    if not unchanged:
        return failed("the render changed its inputs (the artifact or a camera)")
    if row["psnr"]["mean"] < quality["psnr_mean_min"]:
        return failed(f"psnr mean {row['psnr']['mean']:.2f} dB, under {quality['psnr_mean_min']:g}")
    if row["psnr"]["worst"] < quality["psnr_worst_min"]:
        worst = classes[int(np.argmin(values))]
        return failed(f"psnr worst {row['psnr']['worst']:.2f} dB ({worst}), under {quality['psnr_worst_min']:g}")
    return {**row, "passed": True}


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


def check(candidate: Path, build_dir: Path, frozen: Path, scenes: list, quick: bool = False, seed: int | None = None,
          device: str = "cuda", confine=landlock.confine, python: str = sys.executable, nvml=None,
          health=node_healthy, workdir: Path | None = None) -> dict:
    """scenes: [(name, mesh, model)]."""
    replay = seed is not None
    seed = seed if replay else int.from_bytes(os.urandom(8), "little") >> 1
    report = {"check": "renderqual", "seed": seed, "replay": replay, "quick": quick, "device": device,
              "scenes": {}}

    def failed(reason: str) -> dict:
        return {**report, "reason": reason, "passed": False}

    try:
        want, quality = freeze_scenes(frozen)
    except (OSError, KeyError, ValueError) as e:
        return failed(f"no scenes or quality frozen in {frozen}/freeze.json: {e}")
    report["quality"] = quality
    report["freeze_sha256"] = refcommon.file_sha256(frozen / "freeze.json")
    if not scenes or len({n for n, _, _ in scenes}) != len(scenes) or any(n not in want for n, _, _ in scenes):
        return failed(f"scenes {[n for n, _, _ in scenes]}: each once, each one the freeze has ({sorted(want)})")
    try:
        import build
        build.verify(build_dir, candidate)
    except (OSError, ValueError, KeyError) as e:
        return failed(f"the build does not match the candidate: {e}")
    rng = np.random.default_rng(seed)
    nvml = nvml if nvml is not None else open_nvml(device)
    for name, mesh_path, model_path in scenes:
        work = Path(tempfile.mkdtemp(prefix=f"renderqual-{name}-", dir=workdir))
        try:
            report["scenes"][name] = check_scene(name, Path(mesh_path), Path(model_path), want[name], quality,
                                                 build_dir.resolve(), rng, QUICK_POSES if quick else POSES, work,
                                                 device, confine, python, nvml, health)
        except Exception as e:  # noqa: BLE001 - the gate needs a report, not a traceback
            report["scenes"][name] = {"passed": False, "reason": f"{type(e).__name__}: {e}"}
        finally:
            shutil.rmtree(work, ignore_errors=True)
    bad = [n for n, r in report["scenes"].items() if not r["passed"]]
    infra = [n for n in bad if report["scenes"][n].get("infrastructure")]
    if infra:
        report["infrastructure"] = f"{infra[0]}: {report['scenes'][infra[0]]['infrastructure']}"
    if bad:
        return failed(f"{bad[0]}: {report['scenes'][bad[0]]['reason']}")
    return {**report, "passed": True}


def parse_scene(text: str) -> tuple:
    name, mesh, model = text.split(":")
    return name, Path(mesh), Path(model)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", action="append", default=[], type=parse_scene)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    if args.seed is not None and args.report:
        print("renderqual: --seed replays a recorded seed by hand; the gate's form (--report) always draws fresh",
              file=sys.stderr)
        return 2
    refcommon.stderr_to_log(args.report)
    # A child subreaper, as bench is (fitrun.subreaper): a process a candidate's child left behind, even one that
    # called setsid, becomes this one's, so childrun and fitrun find it, kill it and refuse the candidate.
    import fitrun
    fitrun.subreaper()
    report = check(Path(args.candidate), Path(args.build), Path(args.frozen), args.scene, args.quick, args.seed,
                   args.device)
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
