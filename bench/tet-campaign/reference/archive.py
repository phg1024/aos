"""Gate check `archive`: copy what the gate judges, before any candidate code runs.

    python3 -I archive.py --candidate DIR --bench DIR --into DIR --round N
        --scope PATH [--scope PATH ...] [--exclude PATH ...] [--report OUT.json]

--into, in the verification directory, must not exist (a directory the
verifier made beforehand is refused). The check:

- hashes the work, workhash.hash_work over --scope minus --exclude, which
  the driver compares with the verdict's work_at_gate;
- copies the candidate into <into>/candidate, read-only, under the size cap
  (refcommon.copy_candidate), and records the COPY's tree hash. Every later
  check reads the copy, never the workspace: a process an agent left behind
  can still write the workspace, but not the verification directory, so
  what was hashed is what is built and fitted;
- copies the bench record to <into>/record.json.

Exit status: 0 archived, 1 failed (the candidate is missing, too large,
holds a link or a special file, or --into exists).
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import refcommon  # noqa: E402
import workhash  # noqa: E402


def archive(candidate: Path, bench: Path, into: Path, round_no: int, scopes: list, excluded: list) -> dict:
    report = {"check": "archive", "round": round_no, "candidate": str(candidate), "into": str(into),
              "scopes": scopes, "excluded": excluded}
    report["work"] = workhash.hash_work(scopes, excluded)
    failures = []
    if into.exists() or into.is_symlink():
        return {**report, "failures": [f"{into} exists: the archive is made only by this check"], "passed": False}
    try:
        into.mkdir(parents=True)
        report["candidate_sha256"] = refcommon.copy_candidate(candidate, into / "candidate")
        report["candidate_files"] = len(refcommon.candidate_files(into / "candidate"))
    except (OSError, ValueError) as e:
        failures.append(f"cannot archive the candidate: {e}")
    record = bench / "record.json"
    try:
        if record.is_symlink() or not record.is_file():
            raise OSError(f"{record} is not a regular file")
        shutil.copyfile(record, into / "record.json")
        report["record_sha256"] = refcommon.file_sha256(into / "record.json")
    except OSError as e:
        report["record_error"] = str(e)
    report["failures"] = failures
    report["passed"] = not failures
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--into", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--scope", action="append", default=[])
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    refcommon.stderr_to_log(args.report)
    report = archive(Path(args.candidate), Path(args.bench), Path(args.into), args.round, args.scope, args.exclude)
    refcommon.report_to(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
