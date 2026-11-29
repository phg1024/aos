"""The card-memory lines of a guardcal report, and nothing else: for eval, which must not read the report itself (it
holds test-photo scores). Standard library; reads one file, prints, writes nothing.

    python3 -I guardcal_mem.py REPORT.json

One line per scene not measured (model null), then one per model, as JSON: {"scene", "model", "render_peak_mib"
(the NVML peak of the renders the row was scored from; a scene's, of the reference's renders), "nvml_peak_mib",
"steps", "target_seconds" (a distillation's: its peak, its steps, its target pass), "error"}, each null where the
row has none. No other field of the report is printed. Exit status: 0 printed, 2 usage or a report it cannot read.
"""

from __future__ import annotations

import json
import sys


def lines(report: dict) -> list:
    out = []

    def error(row: dict):
        return None if row.get("error") is None else str(row["error"])[:300]

    for scene, row in (report.get("scenes") or {}).items():
        if "error" in row:
            out.append({"scene": scene, "model": None, "render_peak_mib": row.get("render_nvml_peak_mib"),
                        "nvml_peak_mib": None, "steps": None, "target_seconds": None, "error": error(row)})
        for label, model in (row.get("models") or {}).items():
            distill = model.get("distill") or {}
            out.append({"scene": scene, "model": label, "render_peak_mib": model.get("render_nvml_peak_mib"),
                        "nvml_peak_mib": distill.get("nvml_peak_mib"), "steps": distill.get("steps"),
                        "target_seconds": distill.get("target_seconds"), "error": error(model)})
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
