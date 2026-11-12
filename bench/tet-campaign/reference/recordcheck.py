"""Gate check `recordcheck`: the bench record is for the candidate the gate judges.

    python3 -I recordcheck.py --record RECORD.json --archive DIR --round N [--report OUT.json]

The evidence rules establish that the record came from bench.py and was not
changed after its run; this check ties it to the archived copy (archive.py's
<archive>/candidate), which is what every later check reads. It fails unless:

- the record is bench.py's, for round N, with status "measured";
- the record file is the one the archive check copied, byte for byte;
- the record's candidate_sha256 is the archived copy's tree hash, computed
  again here;
- the record's own copy of what it measured (its "archived" directory,
  relative to the record) still hashes to candidate_sha256.

Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import refcommon  # noqa: E402


def check(record_path: Path, archive: Path, round_no: int) -> dict:
    report = {"check": "recordcheck", "record": str(record_path), "archive": str(archive), "round": round_no}
    try:
        data = record_path.read_bytes()
        record = json.loads(data)
    except (OSError, ValueError) as e:
        return {**report, "failures": [f"no readable record: {e}"], "passed": False}
    failures = []
    try:
        report["archived_sha256"] = refcommon.tree_hash(archive / "candidate")
    except (OSError, ValueError) as e:
        return {**report, "failures": [f"cannot hash the archived candidate: {e}"], "passed": False}
    report["record_candidate_sha256"] = record.get("candidate_sha256")
    if record.get("tool") != "bench.py":
        failures.append(f"tool {record.get('tool')!r}, not bench.py")
    if record.get("status") != "measured":
        failures.append(f"status {record.get('status')!r}: {record.get('reason', '')}")
    if record.get("round") != round_no:
        failures.append(f"round {record.get('round')!r}, want {round_no}")
    try:
        if (archive / "record.json").read_bytes() != data:
            failures.append("the record is not the one the archive check copied")
    except OSError as e:
        failures.append(f"no archived record: {e}")
    if record.get("candidate_sha256") != report["archived_sha256"]:
        failures.append("the record is for a different candidate than the one judged")
    measured = record.get("archived")
    if not isinstance(measured, str) or not measured or os.path.isabs(measured) or ".." in Path(measured).parts:
        failures.append("the record names no archived source inside its directory")
    else:
        try:
            if refcommon.tree_hash(record_path.parent / measured) != record.get("candidate_sha256"):
                failures.append("the bench's own copy differs from what the record says it measured")
        except (OSError, ValueError) as e:
            failures.append(f"cannot hash the bench's copy: {e}")
    return {**report, "failures": failures, "passed": not failures}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--record", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    refcommon.stderr_to_log(args.report)
    report = check(Path(args.record), Path(args.archive), args.round)
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
