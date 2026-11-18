"""A kept candidate's gate checks run again, with no agents: the ledger's re-gate of the best (ledger.py: after a
round its verifier refused, the best is re-gated before anything else), and the post-hoc re-gate of every past
best under the gate as it is now.

    python3 -I regate.py --candidate DIR --sha256 H --python PY --reference REF --frozen DIR \
        --scene NAME:MESH:MODEL [--scene ...] --out DIR [--checks C,C,...] [--round R --after N]

DIR is a kept copy (candidates/<H>), and must still hash to H. The checks, in the gate's order, each the gate's
own command with its report in OUT/<check>.json (the arguments make_workflow.CHECKS gives the gate):
- archive: the candidate copied to OUT/candidate, read-only, as the archive check copies it (refcommon's cap
  and refusals), its copy hashing to H; every later check reads the copy. (recordcheck has no round's bench
  record to check, and is not run.)
- purity, build, renderqual (fresh poses, and the repeat check), speed (bench.py --gate: every scene).
--checks defaults to build,renderqual, the driver's re-gate: a defect is what a verifier finds, not slowness.
Each check runs while the ones it needs passed (archive, then build before renderqual and speed); a check that
fails does not stop the others. The build and the copy are removed after.

Prints the record (the ledger's, with --round and --after): {"candidate_sha256", "outcome", "reason", "seconds",
"checks": {check: {"passed", "reason"}}, "renderqual": {"seed", per scene "passed", "psnr_worst",
"repeat_worst"}, "speedup", "round", "after"}. outcome: "passed", every check passed; "failed", a check refused
the candidate (the ledger dethrones it); "infrastructure" otherwise: a build that no longer builds, a check
that did not finish, reported nothing or blamed the node (the best stands); a refusal outranks infrastructure.
reason is the first check's of that outcome. Exit status: 0 printed, 1 the copy is not the candidate kept (a pipeline failure), 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import refcommon  # noqa: E402

CHECKS = ("archive", "purity", "build", "renderqual", "speed")
DEFAULT_CHECKS = ("build", "renderqual")
# The gate's own bounds (make_workflow.CHECKS), with room for a slow node.
SECONDS = {"purity": 300.0, "build": 2400.0, "renderqual": 2400.0, "speed": 3000.0}


def run(argv: list, seconds: float) -> str | None:
    """None when the command ran to its end, or why it did not; its process group is killed past the bound."""
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        return f"{Path(argv[2]).name} did not start: {e}"
    try:
        proc.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return f"{Path(argv[2]).name} ran past {seconds:.0f} s"
    return None


def report(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def remove(path: Path) -> None:
    """The build's and the archive's copies of the candidate are read-only; made writable again, then removed."""
    for dirpath, _, _ in os.walk(path):
        try:
            os.chmod(dirpath, 0o755)
        except OSError:
            pass
    import shutil
    shutil.rmtree(path, ignore_errors=True)


def regate(args, runner=run) -> dict:
    began = time.monotonic()
    record = {"candidate_sha256": args.sha256, "outcome": "passed", "reason": "", "checks": {}, "renderqual": None,
              "speedup": None}
    if args.round is not None:
        record.update(round=args.round, after=args.after)
    out, python, ref = Path(args.out), args.python, Path(args.reference)
    checks = [c for c in CHECKS if c in args.checks]
    judged = args.candidate
    scenes = ["--frozen", args.frozen, *[a for s in args.scene for a in ("--scene", s)]]

    def note(name: str, outcome: str, reason: str = "") -> None:
        record["checks"][name] = {"passed": outcome == "passed", "reason": reason}
        # A refusal outranks infrastructure: a check that judged the candidate defective is not undone by
        # another that could not finish. The first check of the outcome that stands gives the reason.
        rank = {"passed": 0, "infrastructure": 1, "failed": 2}
        if rank[outcome] > rank[record["outcome"]]:
            record.update(outcome=outcome, reason=f"{name}: {reason}"[:600])

    def command(name: str, script: str, *argv) -> dict:
        """The check's report, after noting how it went."""
        path = out / f"{name}.json"
        why = runner([python, "-I", str(ref / script), *argv, "--report", str(path)], SECONDS[name])
        got = report(path)
        if why or not got:
            note(name, "infrastructure", why or "no report")
        elif got.get("infrastructure"):
            note(name, "infrastructure", str(got["infrastructure"]))
        elif got.get("passed"):
            note(name, "passed")
        else:
            note(name, "failed" if name != "build" else "infrastructure", str(got.get("reason", "")))
        return got

    try:
        if "archive" in checks:
            try:
                copied = refcommon.copy_candidate(Path(args.candidate), out / "candidate")
            except (OSError, ValueError) as e:
                copied = f"refused ({e})"
            if copied == args.sha256:
                note("archive", "passed")
                judged = str(out / "candidate")
            else:
                note("archive", "failed", f"the copy hashes to {copied}, not {args.sha256}")
                return record
        if "purity" in checks:
            command("purity", "purity.py", "--candidate", judged)
        if any(c in checks for c in ("build", "renderqual", "speed")):
            command("build", "build.py", "--candidate", judged, "--out", str(out / "build"))
            if not record["checks"]["build"]["passed"]:
                return record
        built = ["--candidate", judged, "--build", str(out / "build")]
        if "renderqual" in checks:
            got = command("renderqual", "renderqual.py", *built, *scenes)
            if got:
                record["renderqual"] = {"seed": got.get("seed"), "scenes": {
                    name: {"passed": row.get("passed"), "psnr_worst": (row.get("psnr") or {}).get("worst"),
                           "repeat_worst": (row.get("repeat") or {}).get("worst")}
                    for name, row in (got.get("scenes") or {}).items()}}
        if "speed" in checks:
            record["speedup"] = command("speed", "bench.py", "--gate", *built, *scenes).get("speedup")
        return record
    finally:
        remove(out / "build")
        remove(out / "candidate")
        record["seconds"] = round(time.monotonic() - began, 1)


def parse_checks(text: str) -> tuple:
    names = tuple(c for c in text.split(",") if c)
    unknown = [c for c in names if c not in CHECKS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"checks from {','.join(CHECKS)}, not {text!r}")
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", type=parse_checks, default=DEFAULT_CHECKS)
    ap.add_argument("--round", type=int)
    ap.add_argument("--after", type=int)
    args = ap.parse_args(argv)
    if not args.scene or (args.round is None) != (args.after is None):
        print("regate: at least one --scene, and --round with --after or neither", file=sys.stderr)
        return 2
    try:
        got = refcommon.tree_hash(Path(args.candidate))
    except (OSError, ValueError) as e:
        got = f"unreadable ({e})"
    if got != args.sha256:
        print(f"regate: {args.candidate} hashes to {got}, not the kept {args.sha256}", file=sys.stderr)
        return 1
    Path(args.out).mkdir(parents=True, exist_ok=True)
    print(json.dumps(regate(args), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
