"""Stage times, for measurement only (Ch 15 intervention 1). With AOS_TET_STAGE_TIMES=1 in its environment, a gate
check (prepare.py, renderqual.py, bench.py --gate) notes when each of its stages starts and ends, and writes them to
<report>.stages.json beside its report, never into it. Without it, nothing is noted or written, and every check runs
and reports exactly as before. Standard library.

A check takes laps: lap = laps(check="prepare", scene="lego"), then lap("child") after each stage, which records the
stage as running from the previous lap (or laps()) to now. The file holds {"pid", "script", "rows": [{"stage",
labels..., "start", "end", "seconds"}]}: start and end on the wall clock (time.time(), to line up with the job's 1 Hz
samplers), seconds on the monotonic clock. A row holds a stage's name and times only, never a number from a report.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ENV = "AOS_TET_STAGE_TIMES"
SUFFIX = ".stages.json"

_rows: list = []


def enabled() -> bool:
    return os.environ.get(ENV) == "1"


def _skip(stage: str) -> None:
    return None


def laps(**labels):
    """A lap function for one run of a stage sequence, labelled with labels; a no-op unless enabled()."""
    if not enabled():
        return _skip
    last = [time.time(), time.perf_counter()]

    def lap(stage: str) -> None:
        wall, mono = time.time(), time.perf_counter()
        _rows.append({"stage": stage, **labels, "start": round(last[0], 3), "end": round(wall, 3),
                      "seconds": round(mono - last[1], 4)})
        last[0], last[1] = wall, mono
    return lap


def path_for(report: str | Path) -> Path:
    """<report>.stages.json: the report's name with its suffix replaced (prepare-lego.json, prepare-lego.stages.json)."""
    report = Path(report)
    return report.with_name(report.stem + SUFFIX)


def write(report: str | Path | None) -> Path | None:
    """Write the rows beside report; nothing unless enabled() and the check writes a report."""
    if not enabled() or not report:
        return None
    path = path_for(report)
    data = {"pid": os.getpid(), "script": Path(sys.argv[0]).name, "rows": _rows}
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path


def rows() -> list:
    return list(_rows)


def reset() -> None:
    _rows.clear()
