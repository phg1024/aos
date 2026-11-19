"""A kept candidate's gate checks run again, with no agents: the ledger's re-gate of the best (ledger.py: after a
round its verifier refused, the best is re-gated before anything else), and the post-hoc re-gate of every past
best under the gate as it is now (the post-hoc grade).

    python3 -I regate.py --candidate DIR --sha256 H --python PY --reference REF --frozen DIR \
        --scene NAME:MESH:MODEL [--scene ...] --photos NAME=TESTDIR ... --photo-bar FILE --out DIR \
        [--checks C,C,...] [--artifacts-dir DIR --artifact NAME=HASH ...] [--round R --after N]
        [--ledger CAMPAIGN --of-round R | --force-pairing] [--node-check-runs RUNS]

DIR is a kept copy (candidates/<H>), and must still hash to H. The candidate and its kept artifacts must be the
pair the campaign's ledger recorded for the round (--ledger, and --round or --of-round: the round's accepted
round_end, its candidate_sha256 and artifacts), so a re-gate run by hand cannot judge one candidate on another's
artifacts; --force-pairing skips that, and the record says so ("pairing"). Part 2 judges the artifacts the round's gate
prepared, kept as <artifacts-dir>/<hash> (the driver keeps an accepted round's, ledger.py records their hashes):
each must still hash to its name, and renderqual and speed are given them as the gate's own prepare checks would
give them (a prepare report per scene in OUT, prepare-<scene>.json, on the gate's budget, freeze.json
prepare_seconds), so nothing is prepared again: a re-gate judges the artifact the round was judged on. The checks,
in the gate's order, each the gate's own command with its report in OUT/<check>.json (the arguments
make_workflow.CHECKS gives the gate):
- archive: the candidate copied to OUT/candidate, read-only, as the archive check copies it (refcommon's cap
  and refusals), its copy hashing to H; every later check reads the copy. (recordcheck has no round's bench
  record to check, and is not run.)
- purity, build;
- prepare (by hand only, never the driver's): each scene's prepare check again (prepare.py, an hour each), into
  OUT/prepared/<scene>, in place of kept artifacts: a new prepare, which a re-fit need not repeat;
- renderqual (fresh poses, the repeat, the guard and the bar: every scene's --photos and --photo-bar, as at the
  gate), speed (bench.py --gate: every scene, its spot check's floors from this re-gate's renderqual report, so
  speed needs renderqual, and runs only once it passed).
--checks defaults to build,renderqual, the driver's re-gate: a defect is what a verifier finds, not slowness.
Each check runs while the ones it needs passed (archive, then build before prepare, renderqual and speed); a
check that fails does not stop the others. The build, the copy and any new prepare are removed after.

Prints the record (the ledger's, with --round and --after): {"candidate_sha256", "outcome", "reason",
"refused_by", "seconds", "checks": {check: {"passed", "reason"}}, "artifacts": {scene: hash}, "renderqual":
{"seed", per scene "passed", "refused_by", "guard_gap", "repeat_worst"}, "speedup", "round", "after"}. outcome:
"passed", every check passed; "failed", a check refused the candidate (the ledger dethrones it); "infrastructure"
otherwise: a build that no longer builds, a check that did not finish, reported nothing or blamed the node (the
best stands); a refusal outranks infrastructure. A check blames the node only through its node check, which cannot
run inside it (no AOS_CH13_RUNS there): "exit status N and the node check failed right after" is the candidate's
child failing, unless the node is unwell. So after the checks, if every cause of a check's infrastructure is that
one, the node check runs here (code/node/health.sh, AOS_CH13_RUNS=RUNS, its output in OUT/health-after.txt): passed,
that check failed the candidate, its reason kept and marked; failed, or not run (no --node-check-runs, the post-hoc
grade by hand), it stays infrastructure. "node_check" records the causes and what the node check said. reason is the first check's of that outcome, and refused_by its
check (renderqual's with its scene and what failed), which ledger.md shows: renderqual's reasons are the gate's,
and may hold a hidden scene's numbers. Exit status: 0 printed, 1 the copy or a kept artifact is not what was kept,
or not the pair the ledger recorded (a pipeline failure), 2 usage.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import refcommon  # noqa: E402
from outcome import NODE_CHECK  # noqa: E402

CHECKS = ("archive", "purity", "build", "prepare", "renderqual", "speed")
DEFAULT_CHECKS = ("build", "renderqual")
# The post-hoc grade: every check on the kept candidate and its kept artifacts.
POST_HOC = ("archive", "purity", "build", "renderqual", "speed")
# The gate's own bounds (make_workflow.CHECKS), with room for a slow node.
SECONDS = {"purity": 300.0, "build": 2400.0, "prepare": 4500.0, "renderqual": 4200.0, "speed": 3000.0}
NODE_CHECK_NOTE = "node check unreachable in the check; the driver's node check after the re-gate passed"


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


def causes_of(got: dict) -> list:
    """A check report's infrastructure causes: its own, and (renderqual's, whose own names the first) each scene's."""
    causes = [str(got["infrastructure"])] if got.get("infrastructure") else []
    for scene, row in (got.get("scenes") or {}).items():
        if isinstance(row, dict) and row.get("infrastructure"):
            cause = f"{scene}: {row['infrastructure']}"
            if cause not in causes:
                causes.append(cause)
    return causes


def node_check(reference: Path, runs: Path, out: Path) -> bool:
    """health.sh, as the driver runs it before a round: True if the node is well."""
    with open(out / "health-after.txt", "wb") as f:
        try:
            return subprocess.run(["bash", str(Path(reference).parent / "node" / "health.sh")], stdout=f,
                                  stderr=subprocess.STDOUT, env={**os.environ, "AOS_CH13_RUNS": str(runs)},
                                  timeout=300).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False


def kept_reports(out: Path, artifacts: dict, frozen: Path, candidate_sha256: str) -> dict:
    """{scene: a prepare report for its kept artifact}, as the gate's prepare check wrote one, on the gate's
    budget, bound to the kept candidate (the ledger records the two together; "kept": the build that made it is
    the round's, not this re-gate's); renderqual and bench hold the artifact to the hash again."""
    budget = float(json.loads((Path(frozen) / "freeze.json").read_text())["prepare_seconds"])
    paths = {}
    for name, (directory, digest) in artifacts.items():
        path = out / f"prepare-{name}.json"
        path.write_text(json.dumps({"check": f"prepare-{name}", "scene": name, "passed": True, "kept": True,
                                    "artifact_dir": str(directory), "artifact_sha256": digest,
                                    "candidate_sha256": candidate_sha256, "build_sha256": None,
                                    "budget_seconds": budget, "prepare_seconds": None, "artifact": None}))
        paths[name] = path
    return paths


def regate(args, runner=run, healthy=None) -> dict:
    began = time.monotonic()
    record = {"candidate_sha256": args.sha256, "outcome": "passed", "reason": "", "refused_by": None, "checks": {},
              "artifacts": {name: digest for name, (_, digest) in args.artifacts.items()}, "renderqual": None,
              "speedup": None}
    if args.round is not None:
        record.update(round=args.round, after=args.after)
    record["pairing"] = getattr(args, "pairing", None)
    out, python, ref = Path(args.out), args.python, Path(args.reference)
    checks = [c for c in CHECKS if c in args.checks]
    judged = args.candidate
    scene_args = ["--frozen", args.frozen, *[a for s in args.scene for a in ("--scene", s)]]
    names = [s.split(":")[0] for s in args.scene]

    kinds = {}  # check: (outcome, reason, refused_by), in the order they ran
    node = {}  # check: its infrastructure causes, when each is the node check's

    def note(name: str, outcome: str, reason: str = "", refused_by: str | None = None) -> None:
        record["checks"][name] = {"passed": outcome == "passed", "reason": reason}
        kinds[name] = (outcome, reason, refused_by)

    def settle() -> None:
        if node:
            if healthy is not None:
                well = healthy()
            elif getattr(args, "node_check_runs", None):
                well = node_check(Path(args.reference), Path(args.node_check_runs), out)
            else:
                well = None
            record["node_check"] = {"causes": {n: c for n, c in node.items()},
                                    "after": None if well is None else ("pass" if well else "fail")}
            if well:
                for name in node:
                    _, reason, refused_by = kinds[name]
                    kinds[name] = ("failed", f"{reason} ({NODE_CHECK_NOTE})", refused_by)
        # A refusal outranks infrastructure: a check that judged the candidate defective is not undone by
        # another that could not finish. The first check of the outcome that stands gives the reason.
        rank = {"passed": 0, "infrastructure": 1, "failed": 2}
        for name, (outcome, reason, refused_by) in kinds.items():
            if rank[outcome] > rank[record["outcome"]]:
                record.update(outcome=outcome, reason=f"{name}: {reason}"[:600], refused_by=refused_by or name)

    def command(name: str, script: str, *argv, seconds: str | None = None) -> dict:
        """The check's report, after noting how it went."""
        path = out / f"{name}.json"
        why = runner([python, "-I", str(ref / script), *argv, "--report", str(path)], SECONDS[seconds or name])
        got = report(path)
        if why or not got:
            note(name, "infrastructure", why or "no report")
        elif got.get("infrastructure"):
            causes = causes_of(got)
            if all(NODE_CHECK.search(c) for c in causes):
                detail = got.get("refused_by")
                node[name] = causes
                note(name, "infrastructure", str(got["infrastructure"]), f"{name} ({detail})" if detail else None)
            else:
                note(name, "infrastructure", next(c for c in causes if not NODE_CHECK.search(c)))
        elif got.get("passed"):
            note(name, "passed")
        else:
            detail = got.get("refused_by")
            note(name, "failed" if name != "build" else "infrastructure", str(got.get("reason", "")),
                 f"{name} ({detail})" if detail else None)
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
        if any(c in checks for c in ("build", "prepare", "renderqual", "speed")):
            command("build", "build.py", "--candidate", judged, "--out", str(out / "build"))
            if not record["checks"]["build"]["passed"]:
                return record
        built = ["--candidate", judged, "--build", str(out / "build")]
        prepared = kept_reports(out, args.artifacts, Path(args.frozen), args.sha256) if args.artifacts else {}
        if "prepare" in checks:
            prepared = {}
            for s in args.scene:
                name = s.split(":")[0]
                got = command(f"prepare-{name}", "prepare.py", *built, "--frozen", args.frozen, "--scene", s,
                              "--out", str(out / "prepared" / name), seconds="prepare")
                if got.get("passed"):
                    prepared[name] = out / f"prepare-{name}.json"
                    record["artifacts"][name] = got.get("artifact_sha256")
        given = [a for name in names if name in prepared for a in ("--prepared", f"{name}={prepared[name]}")]
        if "renderqual" in checks and len(prepared) == len(names):
            photos = [a for p in args.photos for a in ("--photos", p)]
            got = command("renderqual", "renderqual.py", *built, *scene_args, *given, *photos,
                          "--photo-bar", args.photo_bar)
            if got:
                record["renderqual"] = {"seed": got.get("seed"), "scenes": {
                    name: {"passed": row.get("passed"), "refused_by": row.get("refused_by"),
                           "guard_gap": (row.get("guard") or {}).get("gap"),
                           "repeat_worst": (row.get("repeat") or {}).get("worst")}
                    for name, row in (got.get("scenes") or {}).items()}}
        # speed's spot check takes its floors from a passed renderqual on the same artifacts.
        if "speed" in checks and len(prepared) == len(names) and \
                (record["checks"].get("renderqual") or {}).get("passed"):
            record["speedup"] = command("speed", "bench.py", "--gate", *built, *scene_args, *given, "--renderqual",
                                        str(out / "renderqual.json")).get("speedup")
        return record
    finally:
        remove(out / "build")
        remove(out / "candidate")
        remove(out / "prepared")
        settle()
        record["seconds"] = round(time.monotonic() - began, 1)


def pairing(campaign: Path, round_no: int, sha256: str, artifacts: dict) -> str | None:
    """Why the candidate and artifacts are not the pair the ledger recorded for the round's accepted end, or None."""
    import ledger
    try:
        ends = [r for r in ledger.read(campaign) if r["type"] == "round_end" and r["round"] == round_no
                and r["outcome"] == "accepted"]
    except (OSError, ValueError) as e:
        return f"no readable ledger in {campaign}: {e}"
    if not ends:
        return f"the ledger has no accepted round {round_no}"
    end = ends[-1]
    if end.get("candidate_sha256") != sha256:
        return f"round {round_no}'s candidate is {str(end.get('candidate_sha256'))[:12]}, not {sha256[:12]}"
    if artifacts and (end.get("artifacts") or {}) != artifacts:
        return f"round {round_no}'s artifacts are not the ones given: {end.get('artifacts')}"
    return None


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
    ap.add_argument("--photos", action="append", default=[])
    ap.add_argument("--photo-bar")
    ap.add_argument("--artifacts-dir")
    ap.add_argument("--artifact", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", type=parse_checks, default=DEFAULT_CHECKS)
    ap.add_argument("--round", type=int)
    ap.add_argument("--after", type=int)
    ap.add_argument("--ledger", help="the campaign's directory, whose ledger pairs the candidate and its artifacts")
    ap.add_argument("--of-round", type=int, help="the round whose pair to check, by hand (the driver's is --round)")
    ap.add_argument("--force-pairing", action="store_true")
    ap.add_argument("--node-check-runs", help="the campaign's rounds/, for health.sh after the checks (the driver's)")
    args = ap.parse_args(argv)
    names = [s.split(":")[0] for s in args.scene]
    wanted = dict(a.split("=", 1) for a in args.artifact if "=" in a)
    judges = any(c in args.checks for c in ("renderqual", "speed"))
    if not args.scene or (args.round is None) != (args.after is None) or len(wanted) != len(args.artifact) \
            or (wanted and (not args.artifacts_dir or sorted(wanted) != sorted(names) or "prepare" in args.checks)) \
            or (judges and not wanted and "prepare" not in args.checks) \
            or ("renderqual" in args.checks and (not args.photo_bar or len(args.photos) != len(names))) \
            or ("speed" in args.checks and "renderqual" not in args.checks):
        print("regate: at least one --scene; --round with --after or neither; renderqual and speed judge either "
              "every scene's kept --artifact (with --artifacts-dir) or a new prepare (--checks ...,prepare); "
              "renderqual takes every scene's --photos and --photo-bar; speed needs renderqual", file=sys.stderr)
        return 2
    try:
        got = refcommon.tree_hash(Path(args.candidate))
    except (OSError, ValueError) as e:
        got = f"unreadable ({e})"
    if got != args.sha256:
        print(f"regate: {args.candidate} hashes to {got}, not the kept {args.sha256}", file=sys.stderr)
        return 1
    paired_round = args.round if args.round is not None else args.of_round
    if args.force_pairing:
        args.pairing = {"checked": False, "forced": True, "round": paired_round}
    elif not args.ledger or paired_round is None:
        print("regate: --ledger with --round or --of-round, to check the candidate and its artifacts against the "
              "ledger's pair, or --force-pairing", file=sys.stderr)
        return 2
    else:
        why = pairing(Path(args.ledger), paired_round, args.sha256, wanted)
        if why:
            print(f"regate: {why}", file=sys.stderr)
            return 1
        args.pairing = {"checked": True, "forced": False, "round": paired_round, "ledger": str(args.ledger)}
    args.artifacts = {}
    for name, digest in wanted.items():
        directory = Path(args.artifacts_dir) / digest
        try:
            now = refcommon.tree_hash(directory)
        except (OSError, ValueError) as e:
            now = f"unreadable ({e})"
        if now != digest:
            print(f"regate: {name}'s kept artifact {directory} hashes to {now}, not {digest}", file=sys.stderr)
            return 1
        args.artifacts[name] = (directory, digest)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    print(json.dumps(regate(args), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
