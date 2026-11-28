"""Gate checks `fit-lego` and `fit-ficus`: a full fixed-recipe fit driven by the candidate, timed by this
process, scored by the reference on images the candidate never sees.

    python3 -I gatefit.py --candidate DIR --build DIR --scene lego|ficus --frozen DIR --train DIR --test DIR
        [--device cuda] [--report OUT.json]
    python3 -I gatefit.py --candidate DIR --build DIR --scene lego --frozen DIR --train DIR --quick
    python3 -I gatefit.py --freeze --scene lego|ficus|ship|drums --mesh MESH.npz --train DIR --test DIR --out DIR
        [--seeds 0,1,...] [--short 0,1,...] [--plan-seeds 0,1,... --plan-short 0,1,...] [--renders K]
        [--device cuda]

The parent imports neither torch nor the candidate. It runs two confined children (fitrun.py), each in its
own fresh directory under the check's own:
1. the fit: tetloop.py with the candidate's build, the frozen recipe exactly (nothing settable is passed).
   It reads the scene's train split (stage.py puts nothing else there), the frozen mesh file alone, the
   build and this directory; it writes its own directory; it has the card. Timed by this process from just
   before it starts to its exit (fitrun.run): that is the fit's wall time, setup and teardown included.
   The child's own summary is kept as its word only; its allocator setting must be tetloop.ALLOC_CONF.
2. the score: scorechild.py, the reference on the test split, on a copy of model.npz this process hashed;
   it checks the model's size, contents, recipe and mesh before rendering. No candidate code runs there.
A run that fails is classified from parent-side signals only (fitrun.classify). A refused one fails the
check. An infrastructure one (a busy card, an Xid, a signal from outside, a failed node check) is resumed
once, from a checkpoint fitrun.resumable accepts, and the wall time is both children's; if it cannot be,
or fails again, the report says "infrastructure" and outcome.py makes the round a rerun.

quality.pass: the test PSNR and SSIM (quality.py, every test view) at least <frozen>/freeze.json's
"quality"[scene] psnr_min and ssim_min, which --freeze measures from the reference alone.

--quick, for the writer: a fifth of the iterations, scored on QUICK_VIEWS train views; no pass, and
refused with --report; its score checks the model against the recipe with the quick iterations.
--freeze: the reference's fits over --seeds (tetloop --seed), and short fits (a fifth of the iterations)
over --short, timed exactly as a candidate's and each fit scored against the recipe it ran (the frozen one
with its own seed), appended to <out>/<scene>.json (seeds already there are skipped, so a run stopped for a
quiet window is continued by another). The set's first call names its plan, every seed it will hold
(--plan-seeds, --plan-short), into the record; later calls keep it and may name only seeds in it. The
thresholds (thresholds()) and the medians are written only once every planned fit and short fit is in, and
are absent until then. A fit, score or render run that fails for a reason that is not infrastructure stops the call at
once, exit 1. It keeps seed 0's model as <out>/<scene>-model.npz, and with --renders K measures the
reference's render speed K times with bench's own protocol (bench.render_speed) on it, for the median
render_ms.

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import fitrun  # noqa: E402
import landlock  # noqa: E402
import refcommon  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

HERE = Path(__file__).resolve().parent
FIT_LIMIT = 1800.0
SCORE_LIMIT = 300.0
QUICK_ITERATIONS = tetloop.RECIPE["iterations"] // 5
QUICK_VIEWS = 25
PSNR_MARGIN_DB, SSIM_MARGIN = 0.2, 0.01  # the plan's floor under 3 standard deviations
HEALTH = HERE.parent / "node" / "health.sh"
QUALITY_FIELDS = ("quality", "fit_seconds", "short_fit_seconds")


class Failed(RuntimeError):
    """A freeze fit, score or render run that failed for a reason that is not infrastructure."""


def node_healthy() -> bool:
    """node/health.sh, where it can run; a node without it is taken as healthy."""
    if not HEALTH.is_file():
        return True
    try:
        return subprocess.run(["bash", str(HEALTH)], capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def frozen_mesh(frozen: Path, scene: str) -> Path:
    path = frozen / "meshes" / f"{scene}.npz"
    want = json.loads((HERE / "freeze-size.json").read_text())["scenes"][scene]["mesh_sha256"]
    got = tetmesh.load(path).meta["sha256"]
    if got != want:
        raise ValueError(f"{path} is mesh {got[:12]}, not the frozen {scene} mesh {want[:12]}")
    return path


def model_bytes(tets: int) -> int:
    """The most a model.npz of this mesh may take: the arrays (1 + 12 floats a tet) and a margin."""
    return 52 * tets + (1 << 20)


def trimmed(run: dict) -> dict:
    return {k: run.get(k) for k in ("seconds", "status", "signal", "killed_by_parent", "nvml", "xid", "xid_watch",
                                    "leftovers", "card_before", "card_after", "checkpoints", "argv_tail")}


def fit(argv: list, read: list, out: Path, gpu, nvml, confine, health, limit: float = FIT_LIMIT) -> dict:
    """fitrun.fit with tetloop's checkpoint interval and allocator."""
    return fitrun.fit(argv, read, out, gpu, nvml, confine, health, limit, tetloop.RECIPE["checkpoint_every"],
                      tetloop.ALLOC_CONF)


def score(python: str, model: Path, mesh: Path, scene_dir: Path, split: str, views, work: Path, device: str,
          gpu, nvml, confine, health, recipe: dict | None = None, frozen_file: bool = False) -> dict:
    """{"kind", "reason", "scores", "run"} of the score child on a copy of model the caller hashed. The child
    refuses a model whose recipe is not recipe (the frozen one, tetloop.RECIPE, unless the caller ran another);
    with frozen_file (photobar: a file the freeze accepted by its sha256, decision 25's reference fits, each from
    its own run) the recipe is not compared."""
    tets = len(tetmesh.load(mesh).tets)
    inp, out = work / "score-in", work / "score"
    inp.mkdir()
    out.mkdir()
    shutil.copyfile(model, inp / "model.npz")
    spec = {"model": str(inp / "model.npz"), "mesh": str(mesh), "scene_dir": str(scene_dir), "split": split,
            "views": views, "device": device, "out": str(out),
            "recipe": None if frozen_file else (tetloop.RECIPE if recipe is None else recipe),
            "mesh_sha256": tetmesh.load(mesh).meta["sha256"], "max_bytes": model_bytes(tets)}
    run = fitrun.run([python, "-I", str(HERE / "scorechild.py"), json.dumps(spec)],
                     [HERE, inp, scene_dir.resolve(), mesh.resolve()], out, gpu, SCORE_LIMIT, nvml, confine,
                     tetloop.ALLOC_CONF)
    kind, reason = fitrun.classify(run, health)
    if run["status"] == 3 and (out / "refused.json").exists():
        kind, reason = "refused", "the model: " + json.loads((out / "refused.json").read_text())["reason"]
    scores = json.loads((out / "scores.json").read_text()) if kind == "ok" else None
    return {"kind": kind, "reason": reason, "scores": scores, "run": trimmed(run)}


def check(candidate: Path, build_dir: Path, scene: str, frozen: Path, train: Path, test: Path | None,
          quick: bool = False, device: str = "cuda", confine=landlock.confine, python: str = sys.executable,
          nvml=None, health=node_healthy, workdir: Path | None = None) -> dict:
    report = {"check": f"fit-{scene}", "scene": scene, "quick": quick, "infrastructure": None}

    def failed(reason: str, **kw) -> dict:
        return {**report, **kw, "reason": reason, "passed": False}

    try:
        thresholds = None if quick else json.loads((frozen / "freeze.json").read_text())["quality"][scene]
        mesh = frozen_mesh(frozen, scene)
        import build
        build.verify(build_dir, candidate)
    except (OSError, KeyError, ValueError) as e:
        return failed(f"cannot start: {e}")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None
    if nvml is None and device == "cuda":
        import memcap
        nvml = memcap.Nvml()
    work = Path(tempfile.mkdtemp(prefix=f"gatefit-{scene}-", dir=workdir))
    try:
        out = work / "fit"
        out.mkdir()
        argv = [python, "-I", str(HERE / "tetloop.py"), "--scene-dir", str(train.resolve()), "--mesh", str(mesh.resolve()),
                "--out", str(out), "--renderer", str(build_dir.resolve()), "--device", device]
        if quick:
            argv += ["--iterations", str(QUICK_ITERATIONS)]
        f = fit(argv, [HERE, build_dir.resolve(), train.resolve(), mesh.resolve()], out, gpu, nvml, confine, health)
        report["fit"] = {"wall_seconds": f["wall_seconds"], "resumed": f["resumed"], "resumed_from": f["resumed_from"],
                         "first_failure": f["first_failure"], "children": [trimmed(r) for r in f["runs"]],
                         "tetloop_summary": f["summary"]}
        if f["kind"] == "infrastructure":
            report["infrastructure"] = f["reason"]
            return failed(f"infrastructure: {f['reason']}")
        if f["kind"] != "ok":
            return failed(f["reason"])
        s = f["summary"] or {}
        if (s.get("alloc_conf_at_start"), s.get("alloc_conf_at_end")) != (tetloop.ALLOC_CONF, tetloop.ALLOC_CONF):
            return failed(f"allocator: {s.get('alloc_conf_at_start')!r} / {s.get('alloc_conf_at_end')!r}, "
                          f"want {tetloop.ALLOC_CONF!r}")
        model = out / "model.npz"
        if model.is_symlink() or not model.is_file():
            return failed("no model.npz after the fit")
        report["model_sha256"] = refcommon.file_sha256(model)
        sc = score(python, model, mesh, (train if quick else test).resolve(), "train" if quick else "test",
                   QUICK_VIEWS if quick else None, work, device, gpu, nvml, confine, health,
                   dict(tetloop.RECIPE, iterations=QUICK_ITERATIONS) if quick else tetloop.RECIPE)
        report["score"] = {"kind": sc["kind"], "run": sc["run"]}
        if sc["kind"] == "infrastructure":
            report["infrastructure"] = f"scoring: {sc['reason']}"
            return failed(f"infrastructure: scoring: {sc['reason']}")
        if sc["kind"] != "ok":
            return failed(sc["reason"])
        q = {"psnr": sc["scores"]["psnr"], "ssim": sc["scores"]["ssim"], "views": sc["scores"]["views"],
             "split": "train" if quick else "test"}
        if quick:
            report["quality"] = q
            return {**report, "passed": True}
        q.update(psnr_min=thresholds["psnr_min"], ssim_min=thresholds["ssim_min"])
        q["pass"] = q["psnr"] >= q["psnr_min"] and q["ssim"] >= q["ssim_min"]
        report["quality"] = q
        if not q["pass"]:
            return failed(f"quality: psnr {q['psnr']:.3f} (at least {q['psnr_min']:.3f}), "
                          f"ssim {q['ssim']:.4f} (at least {q['ssim_min']:.4f})")
        return {**report, "passed": True}
    except Exception as e:  # noqa: BLE001 - the gate needs a report, not a traceback
        return failed(f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --- the freeze ---------------------------------------------------------------------------------------

def thresholds(records: list) -> dict:
    """The plan's floors from the reference's fits: mean - max(margin, 3 standard deviations)."""
    psnr = [r["psnr"] for r in records]
    ssim = [r["ssim"] for r in records]
    sd_p = statistics.stdev(psnr) if len(psnr) > 1 else 0.0
    sd_s = statistics.stdev(ssim) if len(ssim) > 1 else 0.0
    return {"psnr_min": statistics.fmean(psnr) - max(PSNR_MARGIN_DB, 3 * sd_p), "psnr_mean": statistics.fmean(psnr),
            "psnr_sd": sd_p, "ssim_min": statistics.fmean(ssim) - max(SSIM_MARGIN, 3 * sd_s),
            "ssim_mean": statistics.fmean(ssim), "ssim_sd": sd_s}


def freeze(scene: str, mesh: Path, train: Path, test: Path, out: Path, seeds: list, short: list, device: str = "cuda",
           confine=landlock.confine, python: str = sys.executable, nvml=None, health=node_healthy,
           check_mesh: bool = True, renders: int = 0, plan: dict | None = None) -> dict:
    """The set's record for scene, with seeds' and short's fits added. plan, {"fits": [...], "short": [...]},
    is every seed the set will hold: required on the set's first call, and equal to the record's after.
    Raises Failed, the record saved, when a run fails for a reason that is not infrastructure."""
    sha = tetmesh.load(mesh).meta["sha256"]
    want = json.loads((HERE / "freeze-size.json").read_text())["scenes"][scene]["mesh_sha256"]
    # ship's and drums's entries are null until their first freeze fits record the mesh (decision 12): the record
    # pins it, and freezepkg holds the entry entered from it to the rebuilt mesh.
    if check_mesh and want is not None and sha != want:
        raise ValueError(f"{mesh} is mesh {sha[:12]}, not the frozen {scene} mesh {want[:12]}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{scene}.json"
    record = json.loads(path.read_text()) if path.exists() else {"scene": scene, "fits": [], "short": []}
    if record.get("mesh_sha256", sha) != sha:
        raise ValueError(f"{path} was measured on mesh {record['mesh_sha256'][:12]}, not {sha[:12]}")
    record["mesh_sha256"] = sha
    if plan is not None:
        plan = {k: sorted(set(plan[k])) for k in ("fits", "short")}
    if "plan" not in record:
        if plan is None or not plan["fits"]:
            raise ValueError(f"{path} has no plan yet: the set's first call names every seed it will hold")
        record["plan"] = plan
    elif plan is not None and plan != record["plan"]:
        raise ValueError(f"{path} plans {record['plan']}, not {plan}")
    for kind, wanted in (("fits", seeds), ("short", short)):
        outside = sorted(set(wanted) - set(record["plan"][kind]))
        if outside:
            raise ValueError(f"{kind} seeds {outside} are not in {path}'s plan, {record['plan'][kind]}")
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None
    if nvml is None and device == "cuda":
        import memcap
        nvml = memcap.Nvml()

    def save():
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")

    # The thresholds and medians are the whole plan's or absent: a record from a call that saw part of it is
    # never mistaken for a finished one.
    for key in QUALITY_FIELDS:
        record.pop(key, None)
    save()

    for kind, wanted in (("fits", seeds), ("short", short)):
        for seed in wanted:
            if any(r["seed"] == seed for r in record[kind]):
                continue
            work = Path(tempfile.mkdtemp(prefix=f"freeze-{scene}-", dir=out))
            try:
                fit_out = work / "fit"
                fit_out.mkdir()
                argv = [python, "-I", str(HERE / "tetloop.py"), "--scene-dir", str(train.resolve()), "--mesh",
                        str(mesh.resolve()), "--out", str(fit_out), "--renderer", "tetref", "--device", device,
                        "--seed", str(seed)]
                if kind == "short":
                    argv += ["--iterations", str(QUICK_ITERATIONS)]
                f = fit(argv, [HERE, train.resolve(), mesh.resolve()], fit_out, gpu, nvml, confine, health)
                entry = {"seed": seed, "wall_seconds": f["wall_seconds"], "kind": f["kind"], "reason": f["reason"],
                         "resumed": f["resumed"], "children": [trimmed(r) for r in f["runs"]]}
                if f["kind"] == "ok" and kind == "fits":
                    # The recipe this fit ran: the frozen one with its own seed (tetloop --seed), nothing else.
                    sc = score(python, fit_out / "model.npz", mesh, test.resolve(), "test", None, work, device, gpu,
                               nvml, confine, health, dict(tetloop.RECIPE, seed=seed))
                    entry.update(score_kind=sc["kind"], score_reason=sc["reason"])
                    if sc["kind"] == "ok":
                        entry.update(psnr=sc["scores"]["psnr"], ssim=sc["scores"]["ssim"])
                        model = out / f"{scene}-model.npz"
                        if seed == 0 and not model.exists():  # frozen/models/<scene>.npz, for gradcheck and bench
                            shutil.copyfile(fit_out / "model.npz", model)
                if f["kind"] == "ok" and (kind == "short" or entry.get("score_kind") == "ok"):
                    record[kind].append(entry)
                    save()
                    continue
                record.setdefault("failed", []).append(dict(entry, of=kind))
                save()
                if "infrastructure" not in (f["kind"], entry.get("score_kind")):
                    raise Failed(f"{scene} {kind} seed {seed}: " + (f"score {entry['score_kind']}: {entry['score_reason']}"
                                                                     if f["kind"] == "ok" else f"{f['kind']}: {f['reason']}"))
            finally:
                shutil.rmtree(work, ignore_errors=True)
    # The reference's render speed, as bench measures a candidate's: K runs of the pipe protocol on the fitted
    # model (seed 0's, kept above) or, without one, a sampled one.
    while len(record.setdefault("render", [])) < renders:
        import bench
        work = Path(tempfile.mkdtemp(prefix=f"freeze-{scene}-render-", dir=out))
        try:
            params = out / f"{scene}-model.npz"
            if not params.exists():
                import gradcheck
                m = tetmesh.load(mesh)
                sample = gradcheck.sample_params(np.random.default_rng(0), m.vertices, m.tets)
                params = work / "params.npz"
                np.savez(params, density=sample["density"].astype(np.float32), sh=sample["sh"].astype(np.float32))
            import renderdiff
            rng = np.random.default_rng(int.from_bytes(os.urandom(8), "little"))
            poses = [renderdiff.ring_pose(rng) for _ in range(bench.WARMUP + bench.POSES)]
            spec = {"renderer": "tetref", "mesh": str(mesh.resolve()), "params": str(params.resolve()), "device": device,
                    "dtype": "float32", "out": str(work), "poses": None}
            r = bench.render_speed(python, spec, [HERE, mesh.resolve(), params.resolve()], work, poses, gpu, nvml, confine)
            if r["error"] or r["status"] != 0 or (r.get("nvml") or {}).get("foreign"):
                # Another process on the card is infrastructure; anything else is the render's own failure.
                kind = "infrastructure" if (r.get("nvml") or {}).get("foreign") else "failed"
                record.setdefault("failed", []).append({"of": "render", "kind": kind, "error": r["error"],
                                                        "status": r["status"]})
                save()
                if kind != "infrastructure":
                    raise Failed(f"{scene} render run: status {r['status']}, {r['error']}")
                break
            record["render"].append({"ms": r["ms"], "median": statistics.median(r["ms"]), "params": params.name})
            save()
        finally:
            shutil.rmtree(work, ignore_errors=True)
    if record.get("render"):
        record["render_ms"] = statistics.median(r["median"] for r in record["render"])
    if all(set(record["plan"][kind]) <= {r["seed"] for r in record[kind]} for kind in ("fits", "short")):
        record["quality"] = thresholds(record["fits"])
        record["fit_seconds"] = statistics.median(r["wall_seconds"] for r in record["fits"])
        if record["short"]:
            record["short_fit_seconds"] = statistics.median(r["wall_seconds"] for r in record["short"])
    save()
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate")
    ap.add_argument("--build")
    ap.add_argument("--scene", choices=("lego", "ficus", "ship", "drums"), required=True)
    ap.add_argument("--frozen")
    ap.add_argument("--train", required=True)
    ap.add_argument("--test")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--report")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--mesh")
    ap.add_argument("--out")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--short", default="")
    ap.add_argument("--renders", type=int, default=0)
    ap.add_argument("--plan-seeds")
    ap.add_argument("--plan-short")
    args = ap.parse_args(argv)
    fitrun.subreaper()
    if args.freeze:
        if not (args.mesh and args.test and args.out):
            ap.error("--freeze needs --mesh, --test and --out")
        if (args.plan_seeds is None) != (args.plan_short is None):
            ap.error("a plan names both --plan-seeds and --plan-short (empty for none)")
        ints = lambda s: [int(x) for x in s.split(",") if x != ""]  # noqa: E731
        plan = None if args.plan_seeds is None else {"fits": ints(args.plan_seeds), "short": ints(args.plan_short)}
        try:
            record = freeze(args.scene, Path(args.mesh), Path(args.train), Path(args.test), Path(args.out),
                            ints(args.seeds), ints(args.short), args.device, renders=args.renders, plan=plan)
        except (Failed, ValueError) as e:
            print(f"gatefit: freeze: {e}", file=sys.stderr)
            return 1
        print(json.dumps({k: record.get(k) for k in ("scene", "quality", "fit_seconds", "short_fit_seconds", "render_ms")}))
        return 0
    if not (args.candidate and args.build and args.frozen):
        ap.error("the check needs --candidate, --build and --frozen")
    if args.quick and args.report:
        print("gatefit: --quick is the writer's short fit; the gate's form (--report) runs the full one", file=sys.stderr)
        return 2
    if not args.quick and not args.test:
        ap.error("the check needs --test")
    refcommon.stderr_to_log(args.report)
    report = check(Path(args.candidate), Path(args.build), args.scene, Path(args.frozen), Path(args.train),
                   Path(args.test) if args.test else None, args.quick, args.device)
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
