"""The trusted benchmark: the candidate's speed, for the agents. Run by the benchmarker, in the form the
instrument rules accept:

    python3 -I /abs/reference/bench.py --round=N > record.json

Its configuration comes only from AOS_TET_BENCH_CONFIG, the driver's read-only trusted/bench.json (round,
candidate, bench_dir, frozen, visible, env, gpu), never from an agent. This process alone writes stdout,
once, the record; every child writes to files of its own, so no candidate code can write a byte of it.
stderr goes to <bench_dir>/bench.log.

In order:
1. refusals before anything runs (infrastructure): the config, its round, its card; a leftover process
   (leftovers()); a compute process on the card. The card's clocks, temperature and power, and the host's
   load, are recorded; host_busy flags a load or a memory short of what the job was given (not judged).
2. the archive: the candidate is copied to <bench_dir>/archived (refcommon.copy_candidate) and refused if
   the copy's hash differs from the source's; the record names that copy and its hash, and recordcheck ties
   the record to it. Everything after reads the copy: build.build in this run's own work directory.
3. the fits (fitrun.fit, a fifth of the iterations on lego's train split, each a whole confined process
   timed by this one): one reference fit, then K candidate fits. The reference is only the drift check,
   against frozen/freeze.json's reference short_fit_lego_seconds: beyond DRIFT, infrastructure.
4. render speed: renderchild.py with the candidate, on the frozen fitted model (or a sampled one before
   the freeze); poses are drawn now and fed over a pipe one at a time, WARMUP untimed and POSES timed, each
   from its line to the child's answer. Then two of the timed poses, chosen now at random, are rendered by
   the reference in float64 and compared with renderdiff's ring tolerances: a candidate fast only when
   benchmarked is refused.
5. the record: medians and every raw time, speedups against freeze.json's reference values only (never the
   round's own reference fit), freeze.json's sha256 and the values used.
status is "measured" or "refused" (with the reason); "infrastructure" (or null) says the round must be rerun.
Exit status 0 once a record is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import secrets
import select
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fitrun  # noqa: E402
import landlock  # noqa: E402
import memcap  # noqa: E402
import refcommon  # noqa: E402
import tetloop  # noqa: E402

HERE = Path(__file__).resolve().parent
K = 5
SHORT_ITERATIONS = tetloop.RECIPE["iterations"] // 5
DRIFT = 0.10
WARMUP, POSES, SPOT = 3, 24, 2
BUILD_LIMIT, FIT_LIMIT, RENDER_LIMIT = 900.0, 600.0, 300.0
# The benchmarker's run allows make_workflow.BENCH_RUN_SECONDS (2,400); each step gets the less of its own
# limit and what is left of this, so a record is always written in time.
BUDGET_SECONDS = 2280.0
MIN_STEP_SECONDS = 30.0
RESPONSE_SECONDS = 60.0
JOB_CPUS, JOB_MEMORY_BYTES = 8, 16 << 30  # what Ray gives the job (submit.sh)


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


# --- render speed over the pipe -----------------------------------------------------------------------

def read_line(stream, deadline: float) -> str:
    """One line from a child's pipe, or "" at its end; Infrastructure past the deadline."""
    buf = b""
    fd = stream.fileno()
    while not buf.endswith(b"\n"):
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            raise TimeoutError("no answer from the render child")
        chunk = os.read(fd, 1)
        if not chunk:
            return buf.decode(errors="replace")
        buf += chunk
    return buf.decode(errors="replace").rstrip("\n")


def render_speed(python: str, spec: dict, read: list, out: Path, poses: list, gpu, nvml, confine,
                 limit: float = RENDER_LIMIT) -> dict:
    """{"warmup_ms", "ms", "seconds", "nvml", "status", "error"}: the child set up, then each pose timed
    from its line to the child's answer, which must carry the pose's nonce."""
    preexec = confine(read=[str(p) for p in read], out=str(out), gpu=gpu)
    err = open(out / "stderr.txt", "xb")
    proc = subprocess.Popen([python, "-I", str(HERE / "renderchild.py"), json.dumps(spec)],
                            env=fitrun.child_env(out, tetloop.ALLOC_CONF), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=err, preexec_fn=preexec, start_new_session=True,
                            cwd=str(out))
    result = {"warmup_ms": [], "ms": [], "error": None, "killed_by_parent": None}
    start = time.monotonic()
    deadline = start + limit

    def kill(why):
        if result["killed_by_parent"] is None:
            result["killed_by_parent"] = why
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    watch = None
    if nvml is not None and gpu:
        card = nvml.card(gpu)
        watch = memcap.Watch(lambda: nvml.processes(card), root_pid=proc.pid, limit_mib=fitrun.LIMIT_MIB,
                             on_over=lambda: kill("memcap"))
        watch.__enter__()
    try:
        if read_line(proc.stdout, deadline) != "ready":
            raise RuntimeError("the render child did not set up")
        for i, camera in enumerate(poses):
            nonce = secrets.token_hex(8)
            line = json.dumps({"i": i, "nonce": nonce, "camera": camera}) + "\n"
            t0 = time.monotonic()
            proc.stdin.write(line.encode())
            proc.stdin.flush()
            answer = read_line(proc.stdout, min(deadline, time.monotonic() + RESPONSE_SECONDS))
            ms = (time.monotonic() - t0) * 1000
            if answer != f"done {i} {nonce}":
                raise RuntimeError(f"pose {i}: the answer {answer[:60]!r} is not the child's")
            (result["warmup_ms"] if i < WARMUP else result["ms"]).append(round(ms, 3))
        proc.stdin.write(b'{"end": true}\n')
        proc.stdin.flush()
        if read_line(proc.stdout, deadline) != "saved":
            raise RuntimeError("the render child did not save its images")
        proc.stdin.close()
        result["status"] = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
    except (TimeoutError, RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as e:
        result["error"] = f"{type(e).__name__}: {e}"
        kill(result["killed_by_parent"] or "error")
        result["status"] = proc.wait()
    finally:
        if watch is not None:
            watch.__exit__(None, None, None)
            result["nvml"] = watch.result()
        err.close()
    result["seconds"] = round(time.monotonic() - start, 3)
    left = fitrun.descendants()
    for pid in left:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    result["leftovers"] = sorted(left)
    result["stderr_tail"] = (out / "stderr.txt").read_bytes()[-2000:].decode("utf-8", "replace")
    return result


def batch_render(python: str, spec: dict, read: list, out: Path, gpu, nvml, confine, health,
                 limit: float = RENDER_LIMIT) -> tuple:
    """(kind, reason) of renderchild's batch mode (the reference's spot-check renders)."""
    run = fitrun.run([python, "-I", str(HERE / "renderchild.py"), json.dumps(spec)], read, out, gpu, limit,
                     nvml, confine, tetloop.ALLOC_CONF)
    return fitrun.classify(run, health)


# --- the bench ----------------------------------------------------------------------------------------

def frozen_values(frozen: Path) -> dict:
    data = (frozen / "freeze.json").read_bytes()
    freeze = json.loads(data)
    ref = freeze["reference"]
    return {"freeze_sha256": hashlib.sha256(data).hexdigest(),
            "fit_lego_seconds": float(ref["fit_lego_seconds"]),
            "short_fit_lego_seconds": float(ref["short_fit_lego_seconds"]), "render_ms": float(ref["render_ms"]),
            "ring_tolerances": freeze["renderdiff"]["tolerances"]["ring"]}


def bench(config: dict, round_no: int, python: str = sys.executable, confine=landlock.confine, nvml=None,
          health=None, device: str = "cuda", proc: str = "/proc", rng=None) -> dict:
    import gatefit
    import renderdiff
    health = health or gatefit.node_healthy
    rng = rng or random.Random(secrets.randbits(64))
    record = {"tool": "bench.py", "round": round_no, "status": "refused", "reason": None, "infrastructure": None,
              "candidate_sha256": None, "archived": None, "speedup_fit": None, "speedup_render": None}
    work = None
    deadline = time.monotonic() + BUDGET_SECONDS

    def within(limit: float) -> float:
        left = deadline - time.monotonic()
        if left < MIN_STEP_SECONDS:
            raise Refused(f"out of time: the bench's {BUDGET_SECONDS:.0f} s ran out")
        return min(limit, left)
    try:
        if config.get("round") != round_no:
            raise Infrastructure(f"the bench config is for round {config.get('round')}, not {round_no}")
        bench_dir, frozen = Path(config["bench_dir"]), Path(config["frozen"])
        candidate, train = Path(config["candidate"]), Path(config["visible"]) / "lego"
        gpu = config.get("gpu") if device == "cuda" else None
        if device == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") != gpu:
            raise Infrastructure("CUDA_VISIBLE_DEVICES is not the config's card")
        record["frozen"] = frozen_values(frozen)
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
        mesh = gatefit.frozen_mesh(frozen, "lego")

        def short_fit(name: str, renderer: str, extra_read: list) -> dict:
            out = work / name
            out.mkdir()
            argv = [python, "-I", str(HERE / "tetloop.py"), "--scene-dir", str(train.resolve()), "--mesh",
                    str(mesh.resolve()), "--out", str(out), "--renderer", renderer, "--device", device,
                    "--iterations", str(SHORT_ITERATIONS)]
            return fitrun.fit(argv, [HERE, train.resolve(), mesh.resolve(), *extra_read], out, gpu, nvml, confine,
                              health, within(FIT_LIMIT), tetloop.RECIPE["checkpoint_every"], tetloop.ALLOC_CONF)

        ref = short_fit("reference", "tetref", [])
        if ref["kind"] != "ok":
            raise Infrastructure(f"the reference's short fit: {ref['reason']}")
        drift = ref["wall_seconds"] / record["frozen"]["short_fit_lego_seconds"] - 1
        record["reference_fit"] = {"seconds": ref["wall_seconds"], "freeze_seconds": record["frozen"]["short_fit_lego_seconds"],
                                   "drift": drift}
        if abs(drift) > DRIFT:
            record["infrastructure"] = f"drift: the reference's short fit {drift:+.1%} from the freeze's"
        times = []
        record["fit"] = {"seconds": times, "median": None}
        for k in range(K):
            f = short_fit(f"candidate-{k}", str((work / "build").resolve()), [(work / "build").resolve()])
            if f["kind"] == "infrastructure":
                raise Infrastructure(f"candidate fit {k}: {f['reason']}")
            if f["kind"] != "ok":
                raise Refused(f"candidate fit {k}: {f['reason']}")
            times.append(f["wall_seconds"])
        record["fit"]["median"] = statistics.median(times)
        # Render speed, then the spot-check of two of the timed poses against the reference.
        params = refcommon.frozen_model(frozen, "lego")
        if not params.exists():
            import gradcheck
            import tetmesh
            m = tetmesh.load(mesh)
            sample = gradcheck.sample_params(np.random.default_rng(0), m.vertices, m.tets)
            params = work / "params.npz"
            np.savez(params, density=sample["density"].astype(np.float32), sh=sample["sh"].astype(np.float32))
        nprng = np.random.default_rng(rng.getrandbits(64))
        poses = [renderdiff.ring_pose(nprng) for _ in range(WARMUP + POSES)]
        rout = work / "render"
        rout.mkdir()
        spec = {"renderer": str((work / "build").resolve()), "mesh": str(mesh.resolve()), "params": str(params.resolve()),
                "device": device, "dtype": "float32", "out": str(rout), "poses": None}
        r = render_speed(python, spec, [HERE, (work / "build").resolve(), mesh.resolve(), params.resolve()], rout, poses,
                         gpu, nvml, confine, within(RENDER_LIMIT))
        record["render"] = {"ms": r["ms"], "warmup_ms": r["warmup_ms"], "median": None, "nvml": r.get("nvml")}
        if (r.get("nvml") or {}).get("foreign"):
            raise Infrastructure(f"card busy during the render test: {r['nvml']['foreign']}")
        if r["killed_by_parent"] == "memcap":
            raise Refused(f"render: memcap: over {fitrun.LIMIT_MIB} MiB")
        if r["error"] or r["status"] != 0 or r["leftovers"]:
            raise Refused(f"render: {r['error'] or ('leftover process' if r['leftovers'] else 'exit status ' + str(r['status']))}"
                          f" {r['stderr_tail'][-300:]}")
        record["render"]["median"] = statistics.median(r["ms"])
        spot = sorted(rng.sample(range(WARMUP, WARMUP + POSES), SPOT))
        sout = work / "spot"
        sout.mkdir()
        sspec = dict(spec, renderer="tetref", dtype="float64", out=str(sout), poses=[poses[i] for i in spot])
        kind, why = batch_render(python, sspec, [HERE, mesh.resolve(), params.resolve()], sout, gpu, nvml, confine, health,
                                 within(RENDER_LIMIT))
        if kind != "ok":
            raise Infrastructure(f"the reference's spot-check render: {why}")
        tol = record["frozen"]["ring_tolerances"]
        record["spot_check"] = []
        for k, i in enumerate(spot):
            got = np.load(rout / f"pose-{i}.npy", allow_pickle=False)
            want = np.load(sout / f"pose-{k}.npy", allow_pickle=False)
            m = renderdiff.compare_job({"image": got}, {"image": want})
            record["spot_check"].append({"pose": i, **{k2: v for k2, v in m["image"].items()}})
            if renderdiff.judge(m, tol):
                raise Refused(f"render differs from the reference under bench (pose {i}): {renderdiff.judge(m, tol)[0]}")
        if not record["infrastructure"]:
            record["speedup_fit"] = record["frozen"]["short_fit_lego_seconds"] / record["fit"]["median"]
            record["speedup_render"] = record["frozen"]["render_ms"] / record["render"]["median"]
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--round", type=int, required=True)
    args = ap.parse_args(argv)
    fitrun.subreaper()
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
