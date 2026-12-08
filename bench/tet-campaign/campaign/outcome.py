"""What one round came to, from what the run left on disk, for the ledger's round_end.

    python3 -I outcome.py ROUND_DIR --round N --attempt A --aos-exit CODE --seconds S
        [--candidate-sha256 H] [--workspace-sha256 W] [--artifacts-dir ARTIFACTS] [--node-check-after pass|fail]
    python3 -I outcome.py --infrastructure REASON OUTCOME.json

Prints one JSON object. The second form rewrites an outcome the driver has
since found was spoiled by the infrastructure (the model endpoint changed or
went away during the round) as infrastructure, keeping what it had found. It reads, and never trusts an agent's word for:

- the gate's verdict: the latest artifact of type "verification" in
  ROUND_DIR/state/artifacts (agentflow/engine.go writes it at the root's exit);
- each gate check's saved report, ROUND_DIR/verification/gate/<name>.json,
  which must be what the gate hashed (refcommon.report_matches): any check
  whose report exists, and every check that passed;
- the bench record, ROUND_DIR/bench/record.json (status, speedups, and an
  "infrastructure" reason for a busy card or a drift failure);
- the coordinator's hypothesis, the first line of ROUND_DIR/coordinator/summary.txt.

Outcomes:

    accepted        verdict pass and every one of CHECKS (or, for the overlap template, OVERLAP_CHECKS) ran
                    and passed
    refused         any other verdict from a run that ended normally; an "unverified" verdict whose
                    evidence the instrument rules refused (untrusted_instrument) has the cause
                    "evidence unverified: instrument rule"
    infrastructure  no verdict (the run died or timed out), or the bench record names an infrastructure cause
    pipeline        the trusted pipeline disagrees with itself: a saved report that is not what the gate
                    hashed, an accepted candidate whose tree is not the one archived, or an archive work hash
                    that is not the verdict's; or the workspace changed after the archive check copied it,
                    which no agent can do once the run has ended (a process outlived its agent)

A child's failure its parent cannot place (childrun.classify, fitrun.classify: "exit status N and the node check
failed right after") is the infrastructure's only if the node is unwell. Inside AOS the node check always fails:
health.sh lies outside every role's confinement, and AOS_CH13_RUNS is not set there. So the driver runs it itself
after the round, outside AOS (--node-check-after): when that passed, such a cause is the candidate's (its child
exited non-zero on a healthy node) and the round is refused, the cause kept and marked; when it failed, or was not
run, the round stays infrastructure. Every other infrastructure cause (a busy card, a signal from outside, the
bench's drift) is infrastructure whatever the driver's check says.

H is the tree hash of the candidate the driver kept (the archive check's copy
when there is one), W the workspace's at the end of the round.

Each prepare-<scene> report gives the scene's prepare (its seconds, the artifact's tets and bytes) and its
artifact's hash, kept as "prepare" and "artifacts"; the driver keeps each artifact by its hash in ARTIFACTS
(--artifacts-dir), and an accepted round whose artifact is not kept there is a pipeline failure. Under the overlap
template the gate's one prepare check (prepare_all.py) binds each scene's prepare-<scene> report by its sha256: each
saved report must hash as bound (else pipeline) and is then read as the serial gate's, and a round its prepare
check refused is refused by the first failed scene's, "gate check prepare-<scene>", as in the serial gate. renderqual's
report gives per scene what refused it (refused_by), the guard, the repeat's worst pair, the PSNR against the
reference on the fresh poses, and on the gate's budget the photo scores, kept as "quality" (outcome.json is the
round's, which no agent reads; ledger.md shows what agents may see), and "infrastructure" (null, or why a child
was spoiled, which makes the round infrastructure); the speed check's "speedup" (bench --gate: the geometric
mean over the four scenes) is an accepted round's "speedup", the ledger's ranking, beside its per-scene speedups
(the benchmarker's record, lego's alone, is kept as "bench"); the archive report {"candidate_sha256": str, "work":
{"sha256": str}}. A round refused by renderqual names its scene and what failed: "gate check renderqual (ficus:
guard)".
Exit status: 0 printed, 2 usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import refcommon  # noqa: E402

NODE_CHECK = re.compile(r"exit status -?\d+ and the node check failed right after$")
NODE_CHECK_NOTE = "node check unreachable in AOS; the driver's node check after the round passed"

# The render campaign's gate (Part 2): each scene's prepare, once, then renderqual and speed on those artifacts.
SCENES = ("lego", "ficus", "ship", "drums")
PREPARES = tuple(f"prepare-{s}" for s in SCENES)
CHECKS = ("archive", "recordcheck", "purity", "build", *PREPARES, "renderqual", "speed")
# The overlap template's gate (make_workflow.overlap): one prepare check over the four scenes in their place.
PREPARE_ALL = "prepare"
OVERLAP_CHECKS = ("archive", "recordcheck", "purity", "build", PREPARE_ALL, "renderqual", "speed")


# What the ledger keeps of each scene's timing: the setup (imports, the artifact onto the card, load()) and the
# warmup frames too, since load() may build structures render uses (smoke-1 round 3).
SCENE_FIELDS = ("speedup", "median", "prepare_seconds", "setup_seconds", "warmup_ms", "artifact", "artifact_sha256")

def load(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def latest_verdict(state: Path):
    index = load(state / "artifacts" / "index.json") or {}
    verdicts = sorted((a for a in index.values() if a.get("type") == "verification"), key=lambda a: a["id"])
    if not verdicts:
        return None, None
    # The index holds the path on the machine that wrote it; this may be a copy.
    artifact = verdicts[-1]
    return artifact["id"], load(state / "artifacts" / "payloads" / f"{artifact['id']}.json")


# A quality figure in the coordinator's words: a number in dB, or within a few words after PSNR or SSIM. The verifier
# can read the test photos and the photo bar, and the coordinator reads its exit text, so a hidden scene's score
# could reach the hypothesis, which ledger.md shows every later agent.
DB_FIGURE = re.compile(r"[-+]?\d+(?:[.,]\d+)?\s*-?\s*dB\b", re.I)
QUALITY_FIGURE = re.compile(r"(\b(?:PSNR|SSIM)\b(?:\W+(?!\d)\w+){0,4}?\W+)([-+]?\d+(?:\.\d+)?|\.\d+)", re.I)
REDACTED = "[redacted]"


def redact(text: str) -> str:
    """text without a quality figure (DB_FIGURE, QUALITY_FIGURE), each replaced by REDACTED."""
    text = DB_FIGURE.sub(REDACTED, text)
    while True:
        out = QUALITY_FIGURE.sub(lambda m: m.group(1) + REDACTED, text)
        if out == text:
            return out
        text = out


def hypothesis(summary: Path) -> str:
    try:
        first = summary.read_text(errors="replace").split("\n", 1)[0].strip()
    except OSError:
        return ""
    return redact(first[len("HYPOTHESIS:"):].strip())[:300] if first.startswith("HYPOTHESIS:") else ""


def infrastructure_causes(bench: dict | None, reports: dict) -> list:
    """Every infrastructure cause the round's reports give, in the order the round met them: the bench record's,
    then each prepare's, renderqual's (its report's and each scene's) and speed's."""
    causes = []
    if bench and bench.get("infrastructure"):
        causes.append(f"bench: {bench['infrastructure']}")
    for name in (PREPARE_ALL, *PREPARES, "renderqual", "speed"):
        report = reports.get(name) or {}
        found = [report.get("infrastructure")]
        if name == "renderqual":  # its report names the first scene's; every scene's counts
            found += [f"{scene}: {row.get('infrastructure')}" for scene, row in (report.get("scenes") or {}).items()
                      if isinstance(row, dict) and row.get("infrastructure")]
        causes += [f"{name}: {c}" for c in found if c and f"{name}: {c}" not in causes]
    return causes


def classify(round_dir: Path, aos_exit: int, candidate_sha256: str | None = None,
             workspace_sha256: str | None = None, artifacts_dir: Path | None = None,
             node_check_after: str | None = None) -> dict:
    round_dir = Path(round_dir)
    gate = round_dir / "verification" / "gate"
    out = {"aos_exit": aos_exit, "verdict": None, "checks": {}, "refused_by": None, "quality": {},
           "prepare": {}, "artifacts": {}, "speedup": None, "speed": None, "bench": None,
           "candidate_sha256": candidate_sha256,
           "workspace_sha256": workspace_sha256,
           "hypothesis": hypothesis(round_dir / "coordinator" / "summary.txt")}

    record = load(round_dir / "bench" / "record.json")
    if isinstance(record, dict):
        out["bench"] = {k: record.get(k) for k in ("status", "speedup", "candidate_sha256", "infrastructure", "reason")}
        scenes = record.get("scenes") if isinstance(record.get("scenes"), dict) else {}
        out["bench"]["scenes"] = {n: {k: (r.get(k) if isinstance(r, dict) else None)
                                      for k in SCENE_FIELDS}
                                  for n, r in scenes.items()}

    verdict_id, verdict = latest_verdict(round_dir / "state")
    if verdict is None:
        return {**out, "outcome": "infrastructure",
                "cause": f"no verdict: aos exited {aos_exit}" + (" (timed out)" if aos_exit in (124, 137) else "")}
    out["verdict"] = {"id": verdict_id, "status": verdict.get("status"), "reason": verdict.get("reason", "")[:1000],
                      "verifier_exit": verdict.get("verifier_exit")}

    reports = {}
    for check in verdict.get("checks") or []:
        name = check["name"]
        out["checks"][name] = {"passed": check.get("passed", False), "exit_code": check.get("exit_code"),
                               "error": check.get("error", "")}
        report_path = gate / f"{name}.json"
        if check.get("output_sha256") and (check.get("passed") or report_path.exists()):
            if not refcommon.report_matches(report_path, check["output_sha256"]):
                return {**out, "outcome": "pipeline",
                        "cause": f"the saved report of gate check {name} is not the output the gate hashed"}
            reports[name] = load(report_path)
    if isinstance(reports.get(PREPARE_ALL), dict):
        # The overlap's prepare check: each scene's report as the serial gate's, held to the hash it bound.
        for scene, row in (reports[PREPARE_ALL].get("scenes") or {}).items():
            if not isinstance(row, dict) or not row.get("report_sha256") or scene not in SCENES:
                continue
            path = gate / f"prepare-{scene}.json"
            try:
                data = path.read_bytes()
            except OSError:
                data = None
            if data is None or hashlib.sha256(data).hexdigest() != row["report_sha256"]:
                return {**out, "outcome": "pipeline",
                        "cause": f"the saved report of prepare-{scene} is not the one gate check prepare bound"}
            reports[f"prepare-{scene}"] = load(path)
    for check in PREPARES:
        report = reports.get(check)
        if isinstance(report, dict):
            scene = check[len("prepare-"):]
            out["prepare"][scene] = {k: report.get(k) for k in ("passed", "prepare_seconds", "artifact")}
            if report.get("passed") and report.get("artifact_sha256"):
                out["artifacts"][scene] = report["artifact_sha256"]
    for name, scene in ((reports.get("renderqual") or {}).get("scenes") or {}).items():
        if isinstance(scene, dict):
            psnr = scene.get("psnr") or {}
            out["quality"][name] = {"passed": scene.get("passed"), "refused_by": scene.get("refused_by"),
                                    "guard": scene.get("guard"), "repeat_worst": (scene.get("repeat") or {}).get("worst"),
                                    "photo": scene.get("photo"), "psnr_mean": psnr.get("mean"),
                                    "psnr_worst": psnr.get("worst"), "classes": psnr.get("classes")}

    speed = reports.get("speed")
    if isinstance(speed, dict):
        scenes = speed.get("scenes") if isinstance(speed.get("scenes"), dict) else {}
        out["speed"] = {"speedup": speed.get("speedup"),
                        "scenes": {n: {k: (r.get(k) if isinstance(r, dict) else None)
                                       for k in SCENE_FIELDS}
                                   for n, r in scenes.items()}}

    archived = (reports.get("archive") or {}).get("candidate_sha256")
    if archived and workspace_sha256 and workspace_sha256 != archived:
        return {**out, "outcome": "pipeline",
                "cause": "the workspace changed after the archive check copied it: a process outlived its agent"}

    # The bench record, prepare, renderqual and speed set infrastructure from their parent's own signals
    # (childrun.classify): a busy card, a signal from outside, a failed node check. The round is rerun, not
    # refused; but a failed node check on a node the driver then found healthy was AOS's confinement, not the node.
    causes = infrastructure_causes(out["bench"], reports)
    other = [c for c in causes if not NODE_CHECK.search(c)]
    if other:
        return {**out, "outcome": "infrastructure", "cause": other[0]}
    note = ""
    if causes and node_check_after != "pass":
        why = "failed" if node_check_after == "fail" else "was not run"
        return {**out, "outcome": "infrastructure", "cause": f"{causes[0]} (the driver's node check after the round {why})"}
    if causes:
        out["node_check"] = {"causes": causes, "note": NODE_CHECK_NOTE}
        note = f": {causes[0]} ({NODE_CHECK_NOTE})"

    failed = next((c["name"] for c in verdict.get("checks") or [] if not c.get("passed")), None)
    ran = [c["name"] for c in verdict.get("checks") or []]
    if failed == PREPARE_ALL:  # named as the serial gate names it: the first scene its prepare refused
        rows = (reports.get(PREPARE_ALL) or {}).get("scenes") or {}
        scene = next((n for n in SCENES if isinstance(rows.get(n), dict) and not rows[n].get("passed")), None)
        failed = f"prepare-{scene}" if scene else failed
    if verdict.get("status") != "pass":
        untrusted = [e for e in verdict.get("evidence") or [] if e.get("status") == "untrusted_instrument"]
        if verdict.get("status") == "unverified" and untrusted:
            # The benchmarker's record was refused by the instrument rules (the command named a file a worker can
            # write, or no run of the publisher wrote it): an agent's mistake, which loses the round. It is not
            # infrastructure, which would rerun the round and let a model that keeps doing it loop.
            why = untrusted[0].get("refused") or ", ".join(untrusted[0].get("untrusted") or []) or "untrusted"
            out["refused_by"] = "evidence unverified: instrument rule"
            return {**out, "outcome": "refused", "cause": f"evidence unverified: instrument rule ({why[:300]})"}
        out["refused_by"] = f"gate check {failed}" if failed else f"verdict {verdict.get('status')}"
        detail = (reports.get("renderqual") or {}).get("refused_by")
        if failed == "renderqual" and detail:
            out["refused_by"] += f" ({detail})"
        return {**out, "outcome": "refused", "cause": out["refused_by"] + note}
    if tuple(ran) not in (CHECKS, OVERLAP_CHECKS) or failed:
        # A pass with checks missing or failed is the engine contradicting itself.
        return {**out, "outcome": "pipeline", "cause": f"verdict pass with checks {ran}, failed {failed}"}

    archive = reports.get("archive") or {}
    work_at_gate = (verdict.get("work_at_gate") or {}).get("sha256")
    if (archive.get("work") or {}).get("sha256") != work_at_gate:
        return {**out, "outcome": "pipeline", "cause": "the archive's work hash is not the verdict's work_at_gate"}
    if candidate_sha256 is not None and archive.get("candidate_sha256") != candidate_sha256:
        return {**out, "outcome": "pipeline",
                "cause": "the candidate the driver kept is not the one the archive check recorded"}
    if sorted(out["artifacts"]) != sorted(SCENES) or (artifacts_dir is not None and not all(
            (Path(artifacts_dir) / h).is_dir() for h in out["artifacts"].values())):
        return {**out, "outcome": "pipeline",
                "cause": "an accepted round's prepared artifacts are not all kept by their hashes"}
    speedup = (out["speed"] or {}).get("speedup")
    if not isinstance(speedup, (int, float)) or speedup <= 0:
        return {**out, "outcome": "pipeline", "cause": "an accepted round's speed report has no speedup"}
    out["speedup"] = float(speedup)
    return {**out, "outcome": "accepted", "cause": "verdict pass and every gate check passed"}


def mark_infrastructure(path: Path, reason: str) -> dict:
    outcome = json.loads(path.read_text())
    if outcome["outcome"] == "pipeline":
        # A pipeline failure stands whatever else happened: it stops the campaign for review.
        outcome["also"] = reason
    else:
        outcome.update({"outcome": "infrastructure", "cause": reason, "was": outcome["outcome"]})
    path.write_text(json.dumps(outcome, sort_keys=True) + "\n")
    return outcome


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--infrastructure"]:
        if len(argv) != 3:
            print("usage: outcome.py --infrastructure REASON OUTCOME.json", file=sys.stderr)
            return 2
        mark_infrastructure(Path(argv[2]), argv[1])
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("round_dir")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--aos-exit", type=int, required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--candidate-sha256")
    ap.add_argument("--workspace-sha256")
    ap.add_argument("--artifacts-dir")
    ap.add_argument("--node-check-after", choices=("pass", "fail"))
    args = ap.parse_args(argv)
    result = classify(Path(args.round_dir), args.aos_exit, args.candidate_sha256, args.workspace_sha256,
                      Path(args.artifacts_dir) if args.artifacts_dir else None, args.node_check_after)
    print(json.dumps({"round": args.round, "attempt": args.attempt, "seconds": args.seconds, **result},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
