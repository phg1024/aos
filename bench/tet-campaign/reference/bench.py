"""The trusted benchmark: the candidate's render speed on every scene's fitted model (decision 12), for the
agents. Run by the benchmarker, in the form the instrument rules accept:

    python3 -I /abs/reference/bench.py --round=N > record.json
    python3 -I /abs/reference/bench.py --reference-speed K --config CONFIG.json --out OUT.json [--package DIR]
    python3 -I /abs/reference/bench.py --gate --candidate DIR --build DIR --frozen DIR --scene NAME:MESH:MODEL ...
        --prepared NAME=PREPARE.json ... --renderqual RENDERQUAL.json [--report OUT.json]          # gate check speed

Its configuration comes only from AOS_TET_BENCH_CONFIG, the driver's read-only trusted/bench.json (round,
candidate, bench_dir, frozen, env, gpu, and "scenes": [{"name", "mesh", "model"}]), never from an agent. This
process alone writes stdout, once, the record; every child writes to files of its own, so no candidate code
can write a byte of it. stderr goes to <bench_dir>/bench.log.

In order:
1. refusals before anything runs (infrastructure): the config, its round, its card; a leftover process
   (leftovers()); a compute process on the card. The card's clocks, temperature and power, and the host's
   load, are recorded; host_busy flags a load or a memory short of what the job was given (not judged).
2. the archive: the candidate is copied to <bench_dir>/archived (refcommon.copy_candidate) and refused if
   the copy's hash differs from the source's; the record names that copy and its hash, and recordcheck ties
   the record to it. Everything after reads the copy: build.build in this run's own work directory.
3. per scene, in the config's order: the scene's mesh and model must be the freeze's; the artifact: the
   candidate's prepare here (prepare.prepare_scene: confined, granted freeze.json agent_prepare_seconds, the
   agents' short budget, reported, not frame time) and its artifact checked (artifact.check, Part 2's format), or
   under --gate the prepare check's (--prepared: its report, the artifact held to its hash; nothing is prepared
   again); then its frames over the pipe (childrun.frames): ring poses at 400 x 400 drawn now
   (poses.ring_pose), WARMUP untimed and POSES timed, each from its line to the child's answer, load() bounded by
   SETUP_LIMIT; then SPOT of the timed poses, chosen now at random, rendered again by the same candidate on the
   same artifact in a batch child (renderchild.py, renderqual's entry point), each timed frame at least
   SPOT_FLOOR against its twin, and (under --gate) against tetref's render of the reference model at least the
   scene's worst ring-pose PSNR in the gate's renderqual report (--renderqual), clamped at freeze.json guard.cap,
   less SPOT_MARGIN: a candidate
   fast only when benchmarked, or accurate only after renderqual's fixed poses, is refused. The scene's speedup is
   the freeze's reference frame time over the median.
4. the drift check: the reference itself (reference/start, the round-1 start of Part 1, built here) on the first
   scene, its median against the freeze's: beyond DRIFT, infrastructure.
5. the record: per scene the frame times (median and every raw time), the speedup, the prepare's seconds and
   budget, the artifact's tets, vertices and bytes and its hash; "speedup", the geometric mean over the scenes,
   which the campaign is judged on; freeze.json's sha256 and the values used.
status is "measured" or "refused" (with the reason); "infrastructure" (or null) says the round must be rerun.
The benchmarker's config names the visible scene alone: its run cannot read the hidden ones (an AOS run reads its
read_paths within its mounts, and a run tool runs any command, so a hidden scene readable by bench there would be
readable by the agent). --gate (the gate's check `speed`, a trusted command) runs the same measurement on the
gate's build of the archived candidate over every scene, hidden ones included; its speedup is the round's.
--reference-speed measures a package (--package; the freeze's reference, reference/start, by default: the
denominator; Part 2's start, reference/start2, for its speedup) K times over the config's scenes, without the spot
check or the drift check, into OUT. Exit status 0 once a record is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import secrets
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import childrun  # noqa: E402
import fitrun  # noqa: E402
import landlock  # noqa: E402
import memcap  # noqa: E402
import poses as posegen  # noqa: E402
import refcommon  # noqa: E402
import stagetimes  # noqa: E402
import tetmesh  # noqa: E402

HERE = Path(__file__).resolve().parent
DRIFT = 0.10
WARMUP, POSES, SPOT = 3, 24, 3
# The spot check's floor: renderqual.REPEAT's, two renders of one pose by one candidate (an exact renderer's differ
# by atomic-add order, far above it).
SPOT_FLOOR = 100.0
# The spot check's second test, at the gate: each timed spot frame against tetref's image of the reference model at
# least the scene's worst ring-pose PSNR in the gate's own renderqual report, clamped at the guard's cap, less
# this (a renderer accurate only when it has seen renderqual's public fixed poses is fast and wrong here, and its
# twin agrees with it). The clamp: an exact renderer's PSNR against the reference is noise above any visible error,
# and two draws of it differ by more than the margin.
SPOT_MARGIN = 3.0
BUILD_LIMIT, RENDER_LIMIT = 900.0, 300.0
# The render child's setup, timed by childrun.frames up to the "ready" line: imports, the artifact onto the card and
# the candidate's load(artifact). load() may build what render needs (smoke-1 round 3 built a grid there), so it is
# bounded as prepare is: refused beyond this (the reference's takes about 1.2 s).
SETUP_LIMIT = 60.0
# The benchmarker's run allows make_workflow.BENCH_RUN_SECONDS (2,400); each step gets the less of its own
# limit and what is left of this, so a record is always written in time.
BUDGET_SECONDS = 2280.0
MIN_STEP_SECONDS = 30.0
JOB_CPUS, JOB_MEMORY_BYTES = 8, 16 << 30  # what Ray gives the job (submit.sh)
START = HERE / "start"


class Refused(Exception):
    pass


class Infrastructure(Exception):
    pass


# --- before anything runs -----------------------------------------------------------------------------

def ancestors(pid: int, proc: str = "/proc") -> set:
    out = set()
    while pid > 1:
        out.add(pid)
        try:
            with open(f"{proc}/{pid}/stat") as f:
                stat = f.read()
            pid = int(stat[stat.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def leftovers(round_dir: Path, bench_dir: Path, proc: str = "/proc") -> list:
    """[(pid, rule)] of this user's processes, not this one's ancestors or descendants, that belong to the
    round: its marker in their environment (AOS_CH13_RUN), or their cwd, exe or root under the round's or the
    bench's directory (a process that re-executed itself with a clean environment)."""
    if not os.path.isdir(proc):
        return []
    mine = ancestors(os.getpid(), proc) | memcap.tree(os.getpid(), proc)
    marker = f"AOS_CH13_RUN={round_dir}".encode()
    roots = [str(Path(round_dir).resolve()), str(Path(bench_dir).resolve())]
    found = []
    for name in os.listdir(proc):
        if not name.isdigit() or int(name) in mine:
            continue
        pid = int(name)
        try:
            if os.stat(f"{proc}/{pid}").st_uid != os.getuid():
                continue
        except OSError:
            continue
        try:
            with open(f"{proc}/{pid}/environ", "rb") as f:
                if marker in f.read().split(b"\0"):
                    found.append((pid, "AOS_CH13_RUN"))
                    continue
        except OSError:
            pass
        for link in ("cwd", "exe", "root"):
            try:
                target = os.readlink(f"{proc}/{pid}/{link}")
            except OSError:
                continue
            if any(target == r or target.startswith(r + "/") for r in roots):
                found.append((pid, link))
                break
    return sorted(found)


def host() -> dict:
    load1, load5, _ = os.getloadavg()
    available = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
    except OSError:
        pass
    busy = load1 > JOB_CPUS or (available is not None and available < JOB_MEMORY_BYTES)
    return {"load1": load1, "load5": load5, "mem_available_bytes": available, "host_busy": busy}


def remove(path: Path) -> None:
    """rmtree, after making the read-only copies inside (the build's src) writable again."""
    for dirpath, _, _ in os.walk(path):
        try:
            os.chmod(dirpath, 0o755)
        except OSError:
            pass
    shutil.rmtree(path, ignore_errors=True)


def free_name(parent: Path, stem: str) -> Path:
    for n in range(100):
        path = parent / (stem if n == 0 else f"{stem}-{n}")
        if not path.exists() and not path.is_symlink():
            return path
    raise Refused(f"no free name for {stem} in {parent}")


# --- the bench ----------------------------------------------------------------------------------------

def frozen_values(frozen: Path) -> dict:
    import prepare
    freeze = prepare.freeze(frozen)
    return {"freeze_sha256": freeze["sha256"],
            "reference_ms": {k: float(v["ms"]) for k, v in freeze["reference"]["scenes"].items()},
            "scenes": freeze["scenes"], "prepare_seconds": float(freeze["prepare_seconds"]),
            "agent_prepare_seconds": float(freeze["agent_prepare_seconds"]),
            "max_bytes": {k: int(v) for k, v in freeze["artifact"]["max_bytes"].items()},
            "guard_cap": float(freeze["guard"]["cap"]),
            # Only under verify once: the agents' records (record["frozen"]) are as before otherwise.
            **({"verify_once": True, "checked_under": prepare.checked_under(freeze)} if prepare.verify_once(freeze)
               else {})}


def geomean(values: list) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    d = np.clip(a.astype(np.float64), 0, 1) - np.clip(b.astype(np.float64), 0, 1)
    mse = float((d ** 2).mean())
    return 300.0 if mse == 0 else min(-10 * math.log10(mse), 300.0)


def scene_speed(python: str, build_dir: Path, scene: dict, want: dict, work: Path, gpu, nvml, confine, health,
                within, device: str, rng, spot: bool, prepared: Path | None = None, seconds: float | None = None,
                max_bytes: int | None = None, candidate: Path | None = None,
                reference_floor: float | None = None, checked_under: str | None = None, once: bool = False) -> dict:
    """One scene's artifact, frames and (with spot) spot check: {"prepare_seconds", "budget_seconds", "artifact",
    "artifact_sha256", "setup_seconds", "ms", "warmup_ms", "median", "spot_check"}. The artifact is the gate's
    prepare check's (prepared: its report, held to its hash) or the candidate's prepare here, granted seconds. A
    setup over SETUP_LIMIT is refused. Raises Refused or Infrastructure."""
    import prepare
    name, mesh_path, model_path = scene["name"], Path(scene["mesh"]).resolve(), Path(scene["model"]).resolve()
    lap = stagetimes.laps(part="scene_speed", scene=name, spot=spot)
    mesh = tetmesh.load(mesh_path)
    if mesh.meta["sha256"] != want.get("mesh_sha256") or refcommon.file_sha256(model_path) != want.get("model_sha256"):
        raise Infrastructure(f"{name}: the configured mesh or model is not the freeze's")
    lap("inputs")
    out = {}
    if prepared is not None:
        try:
            art, row = prepare.prepared(name, prepared, max_bytes, candidate, build_dir, checked_under=checked_under)
        except (OSError, KeyError, ValueError) as e:
            raise Refused(f"{name}: the prepare check's artifact: {e}") from None
        out.update(row)
    else:
        art = work / f"{name}-artifact"
        row = prepare.prepare_scene(name, mesh_path, model_path, build_dir, art, within(seconds), max_bytes, device,
                                    confine, python, nvml, health, gpu, workdir=work, candidate=candidate, once=once)
        out.update({k: row.get(k) for k in ("prepare_seconds", "budget_seconds", "artifact", "artifact_sha256")})
        if row.get("infrastructure"):
            raise Infrastructure(f"{name} {row['reason']}")
        if not row["passed"]:
            raise Refused(f"{name} {row['reason']}")
    lap("artifact")
    cams = [posegen.ring_pose(rng) for _ in range(WARMUP + POSES)]
    rout = work / f"{name}-frames"
    rout.mkdir()
    spec = {"build": str(build_dir), "artifact": str(art), "device": device, "out": str(rout), "poses": None}
    r = childrun.frames(python, spec, [HERE, build_dir, art], rout, cams, gpu, nvml, confine,
                        within(RENDER_LIMIT), WARMUP)
    lap("frames_child")
    out.update(ms=r["ms"], warmup_ms=r["warmup_ms"], setup_seconds=r.get("setup_seconds"), median=None)
    kind, why = childrun.classify(r, health)
    if kind == "infrastructure":
        raise Infrastructure(f"{name} frames: {why}")
    if kind != "ok":
        raise Refused(f"{name} frames: {why}")
    if (r.get("setup_seconds") or 0.0) > SETUP_LIMIT:
        raise Refused(f"{name} setup: {r['setup_seconds']:.1f} s, over {SETUP_LIMIT:g} s (imports, the artifact onto "
                      f"the card and load())")
    out["median"] = statistics.median(r["ms"])
    if not spot:
        return out
    # The spot check: SPOT of the timed poses rendered again by the same candidate on the same artifact, in a batch
    # child through renderqual's own entry point (renderchild.py, its candidate setup), which no timing watches.
    # The timed frames must be those frames, to the repeat's floor: a candidate fast only when timed is refused,
    # whatever its model (Part 2's models differ from the reference's render by design).
    picked = sorted(rng.sample(range(WARMUP, WARMUP + POSES), SPOT))
    sout = work / f"{name}-spot"
    sout.mkdir()
    kind, why = childrun.batch(python, {"build": str(build_dir), "artifact": str(art), "device": device,
                                        "out": str(sout), "poses": [cams[i] for i in picked]},
                               [HERE, build_dir, art], sout, gpu, nvml, confine, health, within(RENDER_LIMIT))
    lap("spot_child")
    if kind == "infrastructure":
        raise Infrastructure(f"{name}: the spot check's frames: {why}")
    if kind != "ok":
        raise Refused(f"{name}: the spot check's frames: {why}")
    out["spot_check"] = []
    for k, i in enumerate(picked):
        try:
            got = np.load(rout / f"pose-{i}.npy", allow_pickle=False)
            again = np.load(sout / f"pose-{k}.npy", allow_pickle=False)
        except (OSError, ValueError):
            raise Refused(f"{name}: no image for pose {i} under bench or in its spot check") from None
        if got.shape != again.shape or got.dtype != np.float32 or not np.isfinite(got).all():
            raise Refused(f"{name}: pose {i} under bench is {got.dtype} {list(got.shape)}, not its own frame's "
                          f"{again.dtype} {list(again.shape)}")
        value = psnr(got, again)
        out["spot_check"].append({"pose": i, "psnr": value})
        if value < SPOT_FLOOR:
            raise Refused(f"render differs under bench from the same candidate's frame outside it ({name}, pose {i}): "
                          f"psnr {value:.2f} dB, under {SPOT_FLOOR:g}")
    lap("spot_compare")
    # The same poses by tetref on the reference model: each timed frame at least reference_floor against it (the
    # gate; an agent's bench records the PSNR, judged by nothing).
    tout = work / f"{name}-spot-reference"
    tout.mkdir()
    kind, why = childrun.batch(python, {"renderer": "tetref", "mesh": str(mesh_path), "params": str(model_path),
                                        "dtype": "float32", "device": device, "out": str(tout),
                                        "poses": [cams[i] for i in picked]},
                               [HERE, mesh_path, model_path], tout, gpu, nvml, confine, health, within(RENDER_LIMIT))
    lap("reference_child")
    if kind != "ok":
        raise Infrastructure(f"{name}: the reference's spot-check render: {why}")
    out["spot_reference"] = {"floor": reference_floor, "psnr": []}
    for k, i in enumerate(picked):
        value = psnr(np.load(rout / f"pose-{i}.npy", allow_pickle=False), np.load(tout / f"pose-{k}.npy"))
        out["spot_reference"]["psnr"].append(value)
        if reference_floor is not None and value < reference_floor:
            raise Refused(f"render under bench is further from the reference's than renderqual saw ({name}, pose {i}): "
                          f"psnr {value:.2f} dB, under {reference_floor:.2f} (renderqual's worst, clamped at the "
                          f"guard's cap, less {SPOT_MARGIN:g})")
    lap("reference_compare")
    return out


def preflight(config: dict, round_no: int | None, device: str, nvml, proc: str, record: dict) -> tuple:
    """The refusals before anything runs; (bench_dir, frozen, gpu, nvml)."""
    if round_no is not None and config.get("round") != round_no:
        raise Infrastructure(f"the bench config is for round {config.get('round')}, not {round_no}")
    bench_dir, frozen = Path(config["bench_dir"]), Path(config.get("frozen", ""))
    gpu = config.get("gpu") if device == "cuda" else None
    if device == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") != gpu:
        raise Infrastructure("CUDA_VISIBLE_DEVICES is not the config's card")
    if not config.get("scenes"):
        raise Infrastructure("the bench config names no scenes")
    left = leftovers(bench_dir.parent, bench_dir, proc)
    if left:
        raise Infrastructure(f"leftover process {left[0][0]} ({left[0][1]})"
                             + (f" and {len(left) - 1} more" if len(left) > 1 else ""))
    if nvml is None and device == "cuda":
        nvml = memcap.Nvml()
    if nvml is not None and gpu:
        card = nvml.card(gpu)
        on_card = nvml.processes(card)
        if on_card:
            raise Infrastructure(f"card busy: compute process {[p for p, _ in on_card]}")
        record["card"] = nvml.snapshot(card)
    record["host"] = host()
    return bench_dir, frozen, gpu, nvml


def node_healthy() -> bool:
    import subprocess
    try:
        return subprocess.run(["bash", str(HERE.parent / "node" / "health.sh")], capture_output=True,
                              timeout=120).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def measure(record: dict, python: str, build_dir: Path, scenes: list, values: dict, work: Path, gpu, nvml, confine,
            health, within, device: str, rng, python_build, prepared: dict | None = None,
            candidate: Path | None = None, floors: dict | None = None) -> None:
    """Per scene the prepare, frames and spot check (scene_speed) and the speedup; then the drift check, the
    start package (built here with python_build) on the first scene; record["speedup"], the geometric mean,
    unless the drift makes the measurement infrastructure. Raises Refused or Infrastructure."""
    speedups = []
    for scene in scenes:
        name = scene["name"]
        if name not in values["reference_ms"] or name not in values["scenes"]:
            raise Infrastructure(f"the freeze has no reference for {name}")
        row = scene_speed(python, build_dir, scene, values["scenes"][name], work, gpu, nvml, confine, health, within,
                          device, rng, True, prepared=(prepared or {}).get(name),
                          seconds=values["agent_prepare_seconds"], max_bytes=values["max_bytes"][name],
                          candidate=candidate, reference_floor=(floors or {}).get(name),
                          checked_under=values.get("checked_under"), once=values.get("verify_once", False))
        row["speedup"] = values["reference_ms"][name] / row["median"]
        record["scenes"][name] = row
        speedups.append(row["speedup"])
    lap = stagetimes.laps(part="measure")
    s = python_build(START, work / "start-build")
    lap("start_build")
    if not s["passed"]:
        raise Infrastructure(f"the reference's build: {s['reason']}")
    first = scenes[0]
    (work / "drift").mkdir()
    ref = scene_speed(python, (work / "start-build").resolve(), first, values["scenes"][first["name"]], work / "drift",
                      gpu, nvml, confine, health, within, device, rng, False, seconds=values["agent_prepare_seconds"],
                      max_bytes=values["max_bytes"][first["name"]], once=values.get("verify_once", False))
    lap("drift_scene")
    drift = ref["median"] / values["reference_ms"][first["name"]] - 1
    record["reference_drift"] = {"scene": first["name"], "median": ref["median"],
                                 "freeze_ms": values["reference_ms"][first["name"]], "drift": drift}
    if abs(drift) > DRIFT:
        record["infrastructure"] = f"drift: the reference's frames on {first['name']} {drift:+.1%} from the freeze's"
    if not record["infrastructure"]:
        record["speedup"] = geomean(speedups)


def bench(config: dict, round_no: int, python: str = sys.executable, confine=landlock.confine, nvml=None,
          health=None, device: str = "cuda", proc: str = "/proc", rng=None) -> dict:
    health = health or node_healthy
    rng = rng or random.Random(secrets.randbits(64))
    record = {"tool": "bench.py", "round": round_no, "status": "refused", "reason": None, "infrastructure": None,
              "candidate_sha256": None, "archived": None, "speedup": None, "scenes": {}}
    work = None
    deadline = time.monotonic() + BUDGET_SECONDS

    def within(limit: float) -> float:
        left = deadline - time.monotonic()
        if left < MIN_STEP_SECONDS:
            raise Refused(f"out of time: the bench's {BUDGET_SECONDS:.0f} s ran out")
        return min(limit, left)
    try:
        bench_dir, frozen, gpu, nvml = preflight(config, round_no, device, nvml, proc, record)
        record["frozen"] = values = frozen_values(frozen)
        candidate = Path(config["candidate"])
        # The archive: the copy is what is built, timed and named.
        before = refcommon.tree_hash(candidate)
        archived = free_name(bench_dir, "archived")
        copied = refcommon.copy_candidate(candidate, archived)
        if copied != before:
            raise Refused("the candidate changed while it was copied")
        record.update(candidate_sha256=copied, archived=archived.name)
        work = Path(tempfile.mkdtemp(prefix=".bench-", dir=bench_dir))
        import build
        b = build.build(archived, work / "build", confine=confine, limit=within(BUILD_LIMIT), python=python)
        record["build"] = {k: b.get(k) for k in ("passed", "reason", "seconds", "extensions", "landlock_abi")}
        if not b["passed"]:
            raise Refused(f"build: {b['reason']}")
        measure(record, python, (work / "build").resolve(), config["scenes"], values, work, gpu, nvml, confine, health,
                within, device, rng, python_build=lambda src, out: build.build(src, out, confine=confine,
                                                                              limit=within(BUILD_LIMIT), python=python),
                candidate=archived)
        record["status"] = "measured"
    except Infrastructure as e:
        record["infrastructure"] = str(e)
        record["reason"] = str(e)
    except Refused as e:
        record["reason"] = str(e)
    except Exception as e:  # noqa: BLE001 - the benchmarker publishes a record, whatever went wrong
        record["infrastructure"] = f"{type(e).__name__}: {e}"
        record["reason"] = record["infrastructure"]
    finally:
        if work is not None:
            remove(work)
    return record


def spot_floors(renderqual_report: Path, prepared: dict, cap: float) -> dict:
    """{scene: the reference floor of its spot check}: the gate's renderqual report, which must have passed every
    scene on these very artifacts, its worst ring-pose PSNR per scene (the spot poses are ring poses; near poses
    score lower and would loosen the floor), clamped at cap (the guard's), less SPOT_MARGIN. Refused otherwise."""
    try:
        rq = json.loads(Path(renderqual_report).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f"no renderqual report at {renderqual_report}: {e}") from None
    if not rq.get("passed") or sorted(rq.get("scenes") or {}) != sorted(prepared):
        raise Refused("the gate's renderqual did not pass these scenes")
    floors = {}
    for name, path in prepared.items():
        row = rq["scenes"][name]
        made = json.loads(Path(path).read_text()).get("artifact_sha256")
        if (row.get("prepare") or {}).get("artifact_sha256") != made:
            raise Refused(f"{name}: renderqual judged another artifact than the prepare check's")
        floors[name] = min(float(row["psnr"]["classes"]["ring"]["worst"]), cap) - SPOT_MARGIN
    return floors


def gate(candidate: Path, build_dir: Path, frozen: Path, scenes: list, prepared: dict, renderqual_report: Path,
         python: str = sys.executable, confine=landlock.confine, nvml=None, health=None, device: str = "cuda",
         workdir: Path | None = None, rng=None) -> dict:
    """Gate check `speed`: the same measurement on the gate's own build of the archived candidate, on every scene,
    the hidden ones too, which no agent's run can read (the benchmarker's bench measures the visible scene
    alone), on the prepare checks' artifacts. Its speedup is the round's for the ledger. passed: measured (a spot
    check off the candidate's own frame, or off the reference's by more than renderqual saw, refuses);
    "infrastructure": the round must be rerun."""
    health = health or node_healthy
    rng = rng or random.Random(secrets.randbits(64))
    report = {"check": "speed", "passed": False, "reason": "", "infrastructure": None, "speedup": None, "scenes": {}}
    deadline = time.monotonic() + BUDGET_SECONDS

    def within(limit: float) -> float:
        left = deadline - time.monotonic()
        if left < MIN_STEP_SECONDS:
            raise Refused(f"out of time: the check's {BUDGET_SECONDS:.0f} s ran out")
        return min(limit, left)
    work = None
    lap = stagetimes.laps(part="gate")
    try:
        import build
        build.verify(build_dir, candidate)
        lap("build_verify")
        values = frozen_values(frozen)
        report["freeze_sha256"] = values["freeze_sha256"]
        if sorted(prepared) != sorted(n for n, _, _ in scenes):
            raise Refused(f"--prepared names {sorted(prepared)}: every scene's prepare check, and only those")
        floors = spot_floors(renderqual_report, prepared, values["guard_cap"])
        lap("frozen_values_floors")
        report["spot_floors"] = floors
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None
        if nvml is None and device == "cuda":
            nvml = memcap.Nvml()
        if nvml is not None and gpu:
            on_card = nvml.processes(nvml.card(gpu))
            if on_card:
                raise Infrastructure(f"card busy: compute process {[p for p, _ in on_card]}")
        lap("nvml")
        work = Path(tempfile.mkdtemp(prefix="speed-", dir=workdir))
        measure(report, python, build_dir.resolve(), [{"name": n, "mesh": str(m), "model": str(o)} for n, m, o in scenes],
                values, work, gpu, nvml, confine, health, within, device, rng,
                python_build=lambda src, out: build.build(src, out, confine=confine, limit=within(BUILD_LIMIT),
                                                          python=python), prepared=prepared, candidate=candidate,
                floors=floors)
        report["passed"] = report["infrastructure"] is None
        report["reason"] = report["infrastructure"] or ""
    except Infrastructure as e:
        report.update(infrastructure=str(e), reason=str(e))
    except Refused as e:
        report["reason"] = str(e)
    except (OSError, ValueError, KeyError) as e:
        report["reason"] = f"{type(e).__name__}: {e}"
    except Exception as e:  # noqa: BLE001 - the gate needs a report, not a traceback
        report.update(infrastructure=f"{type(e).__name__}: {e}", reason=f"{type(e).__name__}: {e}")
    finally:
        if work is not None:
            remove(work)
    return report


def parse_scene(text: str) -> tuple:
    name, mesh, model = text.split(":")
    return name, Path(mesh), Path(model)


def parse_named(text: str) -> tuple:
    name, path = text.split("=", 1)
    return name, Path(path)


def reference_speed(config: dict, runs: int, python: str = sys.executable, confine=landlock.confine, nvml=None,
                    health=None, device: str = "cuda", proc: str = "/proc", rng=None, package: Path = START) -> dict:
    """The freeze's frame times of a package (the reference's start, the denominator; or Part 2's start, tet-2
    r10, whose speedup is the campaigns' first best), built and measured as a candidate is, runs times over the
    config's scenes, its prepare granted childrun.AGENT_PREPARE_SECONDS. {"scenes": {name: {"ms": median of the
    runs' medians, "runs": [...], "prepare_seconds": [...], "setup_seconds": [...], "wall_seconds": [...]}},
    "start_sha256", "build_seconds", "wall_seconds", "status"}. The seconds are the run's own, which the freeze
    does not read (reference_block): the whole build, each frames child's setup, each scene's whole pass
    (prepare child, the artifact's checks and re-save, frames), and the record's from preflight to the end."""
    health = health or node_healthy
    rng = rng or random.Random(secrets.randbits(64))
    record = {"tool": "bench.py --reference-speed", "runs": runs, "status": "refused", "reason": None,
              "infrastructure": None, "scenes": {}}
    work = None
    t0 = time.monotonic()
    try:
        bench_dir, _, gpu, nvml = preflight(config, None, device, nvml, proc, record)
        # Before the freeze: the scenes' own hashes, recorded, which the freeze holds its inputs to.
        scenes = {}
        for scene in config["scenes"]:
            scenes[scene["name"]] = {"mesh_sha256": tetmesh.load(Path(scene["mesh"])).meta["sha256"],
                                     "model_sha256": refcommon.file_sha256(Path(scene["model"]))}
        record["inputs"] = scenes
        work = Path(tempfile.mkdtemp(prefix=".refspeed-", dir=bench_dir))
        import build
        t_build = time.monotonic()
        b = build.build(package, work / "build", confine=confine, python=python)
        record["build_seconds"] = round(time.monotonic() - t_build, 3)  # the copy and hashes, and the compile if any
        if not b["passed"]:
            raise Infrastructure(f"the package's build: {b['reason']}")
        record["start_sha256"] = refcommon.tree_hash(package)
        record["package"] = str(package)
        for k in range(runs):
            for scene in config["scenes"]:
                name = scene["name"]
                run_dir = work / f"run-{k}"
                run_dir.mkdir(exist_ok=True)
                t_scene = time.monotonic()
                row = scene_speed(python, (work / "build").resolve(), scene, scenes[name], run_dir, gpu, nvml, confine,
                                  health, lambda limit: limit, device, rng, False,
                                  seconds=childrun.AGENT_PREPARE_SECONDS)
                r = record["scenes"].setdefault(name, {"runs": [], "prepare_seconds": [], "setup_seconds": [],
                                                       "wall_seconds": [], "raw": []})
                r["runs"].append(row["median"])
                r["raw"].append(row["ms"])
                r["prepare_seconds"].append(row["prepare_seconds"])
                r["setup_seconds"].append(row["setup_seconds"])
                r["wall_seconds"].append(round(time.monotonic() - t_scene, 3))
        for r in record["scenes"].values():
            r["ms"] = statistics.median(r["runs"])
            r["cv"] = statistics.pstdev(r["runs"]) / statistics.mean(r["runs"]) if len(r["runs"]) > 1 else 0.0
        record["status"] = "measured"
    except Infrastructure as e:
        record["infrastructure"] = record["reason"] = str(e)
    except Refused as e:
        record["reason"] = str(e)
    except Exception as e:  # noqa: BLE001 - recorded
        record["infrastructure"] = record["reason"] = f"{type(e).__name__}: {e}"
    finally:
        if work is not None:
            remove(work)
    record["wall_seconds"] = round(time.monotonic() - t0, 3)
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--round", type=int)
    ap.add_argument("--reference-speed", type=int)
    ap.add_argument("--config")
    ap.add_argument("--out")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--candidate")
    ap.add_argument("--build")
    ap.add_argument("--frozen")
    ap.add_argument("--scene", action="append", default=[], type=parse_scene)
    ap.add_argument("--prepared", action="append", default=[], type=parse_named)
    ap.add_argument("--renderqual", help="--gate: the gate's renderqual report, for the spot check's floors")
    ap.add_argument("--package", help="--reference-speed: the package to measure (reference/start by default)")
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    fitrun.subreaper()
    if args.gate:
        if not (args.candidate and args.build and args.frozen and args.scene and args.prepared and args.renderqual) \
                or args.round is not None:
            ap.error("--gate takes --candidate, --build, --frozen, --scene, --prepared and --renderqual, and no --round")
        refcommon.stderr_to_log(args.report)
        report = gate(Path(args.candidate), Path(args.build), Path(args.frozen), args.scene, dict(args.prepared),
                      Path(args.renderqual))
        refcommon.report_to(report, args.report)
        stagetimes.write(args.report)
        return 0 if report["passed"] else 1
    if args.reference_speed is not None:
        if not (args.config and args.out) or args.round is not None or args.reference_speed < 1:
            ap.error("--reference-speed K takes --config and --out, and no --round")
        config = json.loads(Path(args.config).read_text())
        record = reference_speed(config, args.reference_speed,
                                 package=Path(args.package).resolve() if args.package else START)
        Path(args.out).write_bytes(refcommon.report_bytes(record))
        return 0 if record["status"] == "measured" else 1
    if args.round is None:
        ap.error("--round is needed")
    record = {"tool": "bench.py", "round": args.round, "status": "refused", "infrastructure": None}
    path = os.environ.get("AOS_TET_BENCH_CONFIG")
    try:
        config = json.loads(Path(path).read_text()) if path else None
    except (OSError, ValueError):
        config = None
    if config is None:
        record.update(reason="no bench config (AOS_TET_BENCH_CONFIG)", infrastructure="no bench config")
    else:
        log = Path(config["bench_dir"]) / "bench.log"
        try:
            fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            sys.stderr.flush()
            os.dup2(fd, 2)
            os.close(fd)
        except OSError:
            pass
        record = bench(config, args.round)
    sys.stdout.buffer.write(refcommon.report_bytes(record))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
