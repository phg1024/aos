"""The serial stage-time run (Ch 15 intervention 1, step 1): one kept candidate through the gate's card checks in
the gate's own form, prepare x4, then renderqual, then speed, with no agents, the stage times on and 1 Hz samplers
throughout. Eval runs it as a Ray job on the campaign card, pinned by UUID. Standard library, plus the reference
package's memcap for NVML.

    python3 -I -B stagerun.py --candidate KEPT/candidate --build KEPT/build --frozen FROZEN
        --scene NAME:MESH:MODEL ... --photos NAME=DIR ... --photo-bar BAR/photo.json --out OUT
        [--python PY] [--reference DIR] [--interval 1] [--overlap]

--candidate is the kept (archived) candidate and --build its build (build.py), which every report binds to; the
scenes, photos and bar are the gate's arguments, passed through as they are. CUDA_VISIBLE_DEVICES must name the
card by UUID (GPU-...): the checks and the card sampler use it. --overlap runs the overlap template's gate (Ch 15
intervention (a)): one prepare check, prepare_all.py, over the scenes at once, in place of prepare per scene.

OUT must not exist. In it:
- gate/: the checks' reports, as the gate writes them (prepare-<scene>.json, renderqual.json, speed.json), each with
  its <report>.stages.json (AOS_TET_STAGE_TIMES=1, reference/stagetimes.py), and the kept artifacts in
  gate/prepared/<scene>. The reports hold hidden scenes' numbers: this script never reads or prints them.
- host.json: nproc (and the CPUs this job may use), total RAM, the device and filesystem OUT is on, the card's UUID
  and memory.
- samples.jsonl: one line a sample (--interval): "t" (wall clock), "cpu" (each core's busy share since the last
  sample, from /proc/stat), "procs" (this job's descendants: pid, ppid, comm, rss_kb, cpu_s since the last sample,
  read_bytes and write_bytes from /proc/<pid>/io where readable), "card" (the compute processes on the card with
  their bytes, memory used, GPU and memory utilization).
- summary.json, also printed: per check its command's name, start, end, seconds and exit code (0 pass, 1 fail),
  and the run's wall seconds. Nothing from a report.

Exit status: 0 if the run went through (whatever the checks decided), 2 on a usage or setup error.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "reference"
STAGE_ENV = "AOS_TET_STAGE_TIMES"


# --- what the node is -------------------------------------------------------------------------------------------

def meminfo_total_kb(text: str) -> int | None:
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1])
    return None


def mount_of(path: Path, mountinfo: str) -> dict | None:
    """The mount path lives on, from /proc/self/mountinfo: {"mount_point", "fstype", "source"}; the longest
    mount point that holds path."""
    best = None
    target = str(path)
    for line in mountinfo.splitlines():
        left, _, right = line.partition(" - ")
        fields, rest = left.split(), right.split()
        if len(fields) < 5 or len(rest) < 2:
            continue
        point = fields[4].replace("\\040", " ")
        inside = target == point or target.startswith(point.rstrip("/") + "/")
        if inside and (best is None or len(point) > len(best["mount_point"])):
            best = {"mount_point": point, "fstype": rest[0], "source": rest[1]}
    return best


def read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def host(out: Path, gpu: str, nvml) -> dict:
    info = {"nproc": os.cpu_count(), "cpus_allowed": None, "mem_total_kb": None, "disk": None, "gpu": gpu,
            "card_memory_bytes": None}
    if hasattr(os, "sched_getaffinity"):
        info["cpus_allowed"] = len(os.sched_getaffinity(0))
    text = read("/proc/meminfo")
    if text:
        info["mem_total_kb"] = meminfo_total_kb(text)
    text = read("/proc/self/mountinfo")
    if text:
        info["disk"] = mount_of(out.resolve(), text)
        source = (info["disk"] or {}).get("source", "")
        name = Path(source).name if source.startswith("/dev/") else ""
        rotational = read(f"/sys/class/block/{name}/queue/rotational") if name else None
        if rotational is None and name:
            # A partition: the queue is its disk's.
            parent = Path(os.path.realpath(f"/sys/class/block/{name}")).parent.name
            rotational = read(f"/sys/class/block/{parent}/queue/rotational")
        info["disk"] = {**(info["disk"] or {}), "rotational": None if rotational is None else rotational.strip() == "1"}
    if nvml is not None:
        try:
            used, total = nvml.memory(nvml.card(gpu))
            info["card_memory_bytes"] = total
        except Exception as e:  # noqa: BLE001 - the record says why
            info["card_error"] = f"{type(e).__name__}: {e}"
    return info


# --- the samplers -------------------------------------------------------------------------------------------------

def cpu_times(text: str) -> dict:
    """{"cpuN": (busy, total)} jiffies from /proc/stat, the per-core lines only."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].startswith("cpu") and parts[0] != "cpu":
            values = [int(v) for v in parts[1:]]
            idle = values[3] + (values[4] if len(values) > 4 else 0)  # idle + iowait
            out[parts[0]] = (sum(values) - idle, sum(values))
    return out


def cpu_shares(before: dict, after: dict) -> dict:
    """Each core's busy share between two cpu_times readings."""
    shares = {}
    for core, (busy, total) in after.items():
        if core in before:
            d_total = total - before[core][1]
            shares[core] = round((busy - before[core][0]) / d_total, 3) if d_total > 0 else 0.0
    return shares


def proc_stat(text: str) -> tuple:
    """(comm, ppid, utime + stime jiffies) from /proc/<pid>/stat; comm may hold spaces and parentheses."""
    left, _, right = text.rpartition(")")
    comm = left.partition("(")[2]
    fields = right.split()
    return comm, int(fields[1]), int(fields[11]) + int(fields[12])


def descendants(root: int, parents: dict) -> set:
    """root and every pid whose chain of parents reaches it."""
    children = {}
    for pid, ppid in parents.items():
        children.setdefault(ppid, []).append(pid)
    out, todo = set(), [root]
    while todo:
        pid = todo.pop()
        if pid in out:
            continue
        out.add(pid)
        todo.extend(children.get(pid, []))
    return out


def io_bytes(text: str | None) -> dict:
    out = {}
    for line in (text or "").splitlines():
        key, _, value = line.partition(":")
        if key in ("read_bytes", "write_bytes"):
            out[key] = int(value)
    return out


def rss_kb(text: str | None) -> int | None:
    for line in (text or "").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return None


class Utilization(ctypes.Structure):
    # nvmlUtilization_t.
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def card_sample(nvml, handle) -> dict:
    out = {}
    try:
        out["processes"] = [{"pid": pid, "bytes": used} for pid, used in nvml.processes(handle)]
        out["memory_used"] = nvml.memory(handle)[0]
        util = Utilization()
        if nvml.lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0:
            out["gpu_util"], out["mem_util"] = util.gpu, util.memory
    except Exception as e:  # noqa: BLE001 - a sample records why it has nothing
        out["error"] = f"{type(e).__name__}: {e}"
    return out


class Sampler(threading.Thread):
    """Writes one line to path every interval seconds until stop() (and once more then)."""

    def __init__(self, path: Path, interval: float, root: int, nvml=None, gpu: str | None = None,
                 proc: str = "/proc", clock=time.time):
        super().__init__(daemon=True)
        self.path, self.interval, self.root, self.proc, self.clock = path, interval, root, proc, clock
        self.nvml = nvml
        self.handle = None
        if nvml is not None and gpu:
            try:
                self.handle = nvml.card(gpu)
            except Exception:  # noqa: BLE001 - samples then hold no card line
                self.handle = None
        self.done = threading.Event()
        self.cpu = None
        self.jiffies = {}
        self.hz = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100

    def sample(self) -> dict:
        row = {"t": round(self.clock(), 3)}
        text = read(f"{self.proc}/stat")
        if text:
            now = cpu_times(text)
            if self.cpu is not None:
                row["cpu"] = cpu_shares(self.cpu, now)
            self.cpu = now
        stats, parents = {}, {}
        try:
            pids = [int(p) for p in os.listdir(self.proc) if p.isdigit()]
        except OSError:
            pids = []
        for pid in pids:
            text = read(f"{self.proc}/{pid}/stat")
            if text:
                try:
                    stats[pid] = proc_stat(text)
                except (IndexError, ValueError):
                    continue
                parents[pid] = stats[pid][1]
        procs = []
        mine = descendants(self.root, parents) if stats else set()
        jiffies = {}
        for pid in sorted(mine):
            if pid not in stats:
                continue
            comm, ppid, cpu = stats[pid]
            jiffies[pid] = cpu
            entry = {"pid": pid, "ppid": ppid, "comm": comm, "rss_kb": rss_kb(read(f"{self.proc}/{pid}/status")),
                     "cpu_s": round((cpu - self.jiffies.get(pid, cpu)) / self.hz, 2)}
            entry.update(io_bytes(read(f"{self.proc}/{pid}/io")))
            procs.append(entry)
        self.jiffies = jiffies
        row["procs"] = procs
        if self.handle is not None:
            row["card"] = card_sample(self.nvml, self.handle)
        return row

    def run(self) -> None:
        with open(self.path, "a") as f:
            while True:
                f.write(json.dumps(self.sample()) + "\n")
                f.flush()
                if self.done.wait(self.interval):
                    f.write(json.dumps(self.sample()) + "\n")
                    return

    def stop(self) -> None:
        self.done.set()
        self.join()


# --- the checks ---------------------------------------------------------------------------------------------------

def commands(python: str, reference: Path, candidate: Path, build: Path, frozen: Path, scenes: list, photos: list,
             photo_bar: str, gate: Path, overlap: bool = False) -> list:
    """[(name, argv)] of the gate's card checks in its order, in its form (make_workflow.CHECKS): prepare per scene,
    then renderqual, then speed. scenes are NAME:MESH:MODEL, photos NAME=DIR, as given. overlap: the overlap
    template's form (make_workflow.overlap), one prepare check over every scene."""
    built = ["--candidate", str(candidate), "--build", str(build)]
    names = [s.split(":", 1)[0] for s in scenes]
    scene_args = [a for s in scenes for a in ("--scene", s)]
    prepared = [a for n in names for a in ("--prepared", f"{n}={gate}/prepare-{n}.json")]
    photo_args = [a for p in photos for a in ("--photos", p)] + ["--photo-bar", photo_bar]
    out = []
    if overlap:
        out.append(("prepare", [python, "-I", str(reference / "prepare_all.py"), *built, "--frozen", str(frozen),
                                *scene_args, "--out", f"{gate}/prepared", "--report", f"{gate}/prepare.json"]))
    for name, scene in zip(names, scenes if not overlap else ()):
        out.append((f"prepare-{name}", [python, "-I", str(reference / "prepare.py"), *built, "--frozen", str(frozen),
                                        "--scene", scene, "--out", f"{gate}/prepared/{name}",
                                        "--report", f"{gate}/prepare-{name}.json"]))
    out.append(("renderqual", [python, "-I", str(reference / "renderqual.py"), *built, "--frozen", str(frozen),
                               *scene_args, *prepared, *photo_args, "--report", f"{gate}/renderqual.json"]))
    out.append(("speed", [python, "-I", str(reference / "bench.py"), "--gate", *built, "--frozen", str(frozen),
                          *scene_args, *prepared, "--renderqual", f"{gate}/renderqual.json",
                          "--report", f"{gate}/speed.json"]))
    return out


def run_checks(checks: list, env: dict, clock=time.time, runner=subprocess.run) -> list:
    """Each check in turn, its output discarded (each writes its report and its own log); its times and exit."""
    rows = []
    for name, argv in checks:
        start, began = clock(), time.monotonic()
        result = runner(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rows.append({"check": name, "start": round(start, 3), "end": round(clock(), 3),
                     "seconds": round(time.monotonic() - began, 3), "exit": result.returncode})
    return rows


def open_nvml(reference: Path):
    sys.path.insert(0, str(reference))
    try:
        import memcap
        return memcap.Nvml()
    except Exception:  # noqa: BLE001 - no card readings, said in host.json
        return None


def main(argv=None, runner=subprocess.run, nvml=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", action="append", required=True)
    ap.add_argument("--photos", action="append", required=True)
    ap.add_argument("--photo-bar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--reference", default=str(REFERENCE))
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--overlap", action="store_true")
    args = ap.parse_args(argv)
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu:
        print("stagerun: CUDA_VISIBLE_DEVICES must name one card by UUID (GPU-...)", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists() or out.is_symlink():
        print(f"stagerun: {out} exists", file=sys.stderr)
        return 2
    gate = out / "gate"
    gate.mkdir(parents=True)
    reference = Path(args.reference).resolve()
    if nvml is None:
        nvml = open_nvml(reference)
    info = host(out, gpu, nvml)
    if nvml is None:
        info["card_error"] = info.get("card_error") or "NVML unavailable"
    (out / "host.json").write_text(json.dumps(info, indent=1) + "\n")
    checks = commands(args.python, reference, Path(args.candidate).resolve(), Path(args.build).resolve(),
                      Path(args.frozen).resolve(), args.scene, args.photos, args.photo_bar, gate.resolve(),
                      args.overlap)
    env = {**os.environ, STAGE_ENV: "1"}
    sampler = Sampler(out / "samples.jsonl", args.interval, os.getpid(), nvml, gpu)
    sampler.start()
    began, start = time.monotonic(), time.time()
    try:
        rows = run_checks(checks, env, runner=runner)
    finally:
        sampler.stop()
    summary = {"start": round(start, 3), "wall_seconds": round(time.monotonic() - began, 3), "checks": rows}
    text = json.dumps(summary, indent=1) + "\n"
    (out / "summary.json").write_text(text)
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
