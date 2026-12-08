"""Gate check `prepare` (the overlap, opt-in: make_workflow's overlap template): the four scenes' prepare checks at
once, each the unchanged prepare.py with the arguments and report its own gate check `prepare-<scene>` would have,
while their children take the card one at a time. A prepare's own work beside its child (the format check, the
re-save, the hashes) is CPU work, so one scene's check runs while the next scene's child has the card.

    python3 -I prepare_all.py --candidate DIR --build DIR --frozen DIR --scene NAME:MESH:MODEL ... --out DIR
        [--device cuda] --report GATE/prepare.json

Each scene's prepare.py writes its artifact to OUT/<scene> and its report to prepare-<scene>.json beside this
check's report, the paths the serial gate's checks use, so renderqual, speed and the driver read them unchanged.
The four share one card lock (childrun.CARD_LOCK, a file beside the reports, removed after): a prepare child holds
it from before it starts until it is reaped and its memcap watch stopped, so no two children share the card and
each child's clock, budget and memcap are what they are in the serial gate. This check is a child subreaper: a
process a prepare left behind is killed and named.

The report: {"check": "prepare", "passed", "reason", "infrastructure", "scenes": {name: {"report",
"report_sha256", "passed", "reason", "infrastructure", "exit_code"}}}. Each scene's report must be what its
prepare.py printed, with nothing on its stderr, and is bound here by its sha256, which outcome.py holds the saved
report to, as it holds this report to the gate's hash. "reason" is the first failed scene's, in the order given;
"infrastructure" is this check's own (a prepare that died without a report, a leftover), never a copy of a
scene's, which outcome.py reads from the scene's report. Exit status: 0 when all passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import childrun  # noqa: E402
import refcommon  # noqa: E402

HERE = Path(__file__).resolve().parent


def scene_name(spec: str) -> str:
    return spec.split(":", 1)[0]


def run_all(argvs: dict, env: dict) -> dict:
    """{name: (exit code, stdout, stderr)} of each argv, all started at once and each waited for."""
    procs = {name: subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE) for name, argv in argvs.items()}
    got = {}

    def wait(name: str, proc) -> None:
        out, err = proc.communicate()
        got[name] = (proc.returncode, out, err)

    threads = [threading.Thread(target=wait, args=(n, p)) for n, p in procs.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return got


def scene_row(name: str, report: Path, code: int, out: bytes, err: bytes) -> dict:
    """The combined report's row for one scene, from its prepare.py's exit, output and saved report."""
    row = {"report": str(report), "report_sha256": None, "passed": False, "reason": "", "infrastructure": None,
           "exit_code": code}
    try:
        data = report.read_bytes()
    except OSError:
        why = f"prepare-{name} wrote no report (exit status {code})"
        return {**row, "reason": why, "infrastructure": why}
    if data != out or err:
        why = f"prepare-{name}'s saved report is not what it printed, or it wrote to stderr"
        return {**row, "reason": why, "infrastructure": why}
    try:
        scene = json.loads(data)
    except ValueError:
        why = f"prepare-{name}'s report is not JSON"
        return {**row, "reason": why, "infrastructure": why}
    passed = scene.get("passed") is True and code == 0
    return {**row, "report_sha256": hashlib.sha256(data).hexdigest(), "passed": passed,
            "reason": "" if passed else str(scene.get("reason") or f"exit status {code}"),
            "infrastructure": scene.get("infrastructure")}


def check(candidate: str, build: str, frozen: str, scenes: list, out: Path, reports: Path, device: str = "cuda",
          python: str = sys.executable, script: Path = HERE / "prepare.py") -> dict:
    report = {"check": "prepare", "passed": False, "reason": "", "infrastructure": None, "scenes": {}}
    names = [scene_name(s) for s in scenes]
    if len(set(names)) != len(names):
        return {**report, "reason": f"a scene is given twice: {names}"}
    reports.mkdir(parents=True, exist_ok=True)
    fd, lock = tempfile.mkstemp(prefix=".card-lock-", dir=reports)
    os.close(fd)
    try:
        argvs = {scene_name(s): [python, "-I", str(script), "--candidate", candidate, "--build", build,
                                 "--frozen", frozen, "--scene", s, "--out", str(out / scene_name(s)),
                                 "--device", device, "--report", str(reports / f"prepare-{scene_name(s)}.json")]
                 for s in scenes}
        got = run_all(argvs, {**os.environ, childrun.CARD_LOCK: lock})
    finally:
        os.unlink(lock)
    rows = {n: scene_row(n, reports / f"prepare-{n}.json", *got[n]) for n in names}
    report["scenes"] = rows
    import fitrun
    left = fitrun.descendants()
    for pid in left:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    own = [r["infrastructure"] for r in rows.values() if r["infrastructure"] and r["report_sha256"] is None]
    if left:
        own.append(f"leftover process {sorted(left)[:4]} after the prepares")
    failed = next((n for n in names if not rows[n]["passed"]), None)
    return {**report, "passed": failed is None and not left,
            "reason": f"{failed}: {rows[failed]['reason']}" if failed else (own[0] if own else ""),
            "infrastructure": own[0] if own else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", required=True, action="append")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--report", required=True)
    args = ap.parse_args(argv)
    refcommon.stderr_to_log(args.report)
    import fitrun
    fitrun.subreaper()
    report = check(args.candidate, args.build, args.frozen, args.scene, Path(args.out), Path(args.report).parent,
                   args.device)
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
