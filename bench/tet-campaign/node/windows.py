"""How long to wait before starting work on the node so that it crosses no quiet window.

    python3 -I windows.py --seconds N [--now ISO-8601]

The windows are Pacific wall-clock times, every day: 06:00-07:00 (apt's daily
upgrade, after which an NVIDIA update can break CUDA until a reboot) and
08:55-09:10 (shared Strata). Work that would overlap a window waits until it
ends. Prints the whole seconds to wait, 0 when it can start now, and the
planned start on stderr. Exit status: 0, or 2 when the work cannot fit
between two windows.
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

PACIFIC = ZoneInfo("America/Los_Angeles")
WINDOWS = ((time(6, 0), time(7, 0)), (time(8, 55), time(9, 10)))


def windows_near(start: datetime, seconds: float) -> list[tuple[datetime, datetime]]:
    """Every window on the days the span [start, start + seconds] can touch, in UTC.

    Python adds a timedelta to an aware datetime in wall-clock time, which is an
    hour off across a daylight saving change, so all arithmetic here is in UTC.
    """
    local = start.astimezone(PACIFIC)
    days = math.ceil(seconds / 86400) + 2
    out = []
    for d in range(-1, days + 1):
        day = local.date() + timedelta(days=d)
        for a, b in WINDOWS:
            out.append((datetime.combine(day, a, PACIFIC).astimezone(timezone.utc),
                        datetime.combine(day, b, PACIFIC).astimezone(timezone.utc)))
    return sorted(out)


def planned_start(now: datetime, seconds: float) -> datetime:
    """The earliest start at or after now whose span overlaps no window."""
    if now.tzinfo is None:
        raise ValueError("now must carry a time zone")
    start = now.astimezone(timezone.utc)
    for _ in range(64):
        end = start + timedelta(seconds=seconds)
        blocking = [(a, b) for a, b in windows_near(start, seconds) if a < end and start < b]
        if not blocking:
            return start
        start = max(b for _, b in blocking)
    raise ValueError(f"{seconds} s of work fits between no two windows")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--now", help="an ISO-8601 time with an offset, for tests")
    args = ap.parse_args(argv)
    now = datetime.fromisoformat(args.now) if args.now else datetime.now(PACIFIC)
    try:
        start = planned_start(now, args.seconds)
    except ValueError as e:
        print(f"windows: {e}", file=sys.stderr)
        return 2
    wait = math.ceil((start - now).total_seconds())
    print(f"windows: start {start.astimezone(PACIFIC):%Y-%m-%d %H:%M:%S %Z}, after {wait} s", file=sys.stderr)
    print(wait)
    return 0


if __name__ == "__main__":
    sys.exit(main())
