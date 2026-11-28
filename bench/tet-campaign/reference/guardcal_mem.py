"""The card-memory lines of a guardcal report, and nothing else: for eval, which must not read the report itself (it
holds test-photo scores). Standard library; reads one file, prints, writes nothing.

    python3 -I guardcal_mem.py REPORT.json

One line per distilled model (a "+distill", "+ring" or "+ring-scratch" row), as JSON: {"scene", "model",
"nvml_peak_mib", "steps", "error"}, each null where the row has none. No other field of the report is printed.
Exit status: 0 printed, 2 usage or a report it cannot read.
"""

from __future__ import annotations

import json
import sys

FITTED = ("+distill", "+ring", "+ring-scratch")


def lines(report: dict) -> list:
    out = []
    for scene, row in (report.get("scenes") or {}).items():
        for label, model in (row.get("models") or {}).items():
            if not label.endswith(FITTED):
                continue
            distill = model.get("distill") or {}
            out.append({"scene": scene, "model": label, "nvml_peak_mib": distill.get("nvml_peak_mib"),
                        "steps": distill.get("steps"),
                        "error": None if model.get("error") is None else str(model["error"])[:300]})
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: guardcal_mem.py REPORT.json", file=sys.stderr)
        return 2
    try:
        with open(argv[0]) as f:
            report = json.load(f)
    except (OSError, ValueError) as e:
        print(f"guardcal_mem: {type(e).__name__}", file=sys.stderr)
        return 2
    for line in lines(report):
        print(json.dumps(line, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
