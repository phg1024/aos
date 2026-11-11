"""Collects a Phase 0 run's fits into summary.json and summary.md.

    python3 -I summarize.py RUN_DIR

Reads every <scene>-s<seed>.json train_blender.py wrote in RUN_DIR. Per scene
and evaluation step it reports the mean (and, with more than one seed, the
sample standard deviation) of test PSNR, SSIM and LPIPS-VGG, training time,
render time per frame, Gaussian count and peak VRAM. Failed fits are listed
with their error. Standard library only. Exit status: 0, or 1 when any fit failed
or the fits disagree on versions.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

FIT_NAME = re.compile(r"^(?P<scene>[a-z]+)-s(?P<seed>\d+)\.json$")
MEASURES = ("psnr", "ssim", "lpips_vgg", "lpips_vgg_3dgs", "train_seconds", "render_ms_median", "gaussians", "peak_reserved_mib")
VERSION_KEYS = ("gsplat", "torch", "torch_cuda", "lpips", "driver", "gpu")


def load_fits(run_dir: Path) -> list[dict]:
    fits = []
    for path in sorted(run_dir.iterdir()):
        m = FIT_NAME.match(path.name)
        if m:
            fit = json.loads(path.read_text())
            fit["_file"] = path.name
            fits.append(fit)
    return fits


def aggregate(values: list[float]) -> dict:
    out = {"n": len(values), "mean": statistics.fmean(values)}
    if len(values) > 1:
        out["std"] = statistics.stdev(values)
    return out


def summarize(fits: list[dict]) -> dict:
    failed = [{"file": f["_file"], "error": f["error"]} for f in fits if "error" in f]
    ok = [f for f in fits if "error" not in f]
    versions = {}
    for f in ok:
        for k in VERSION_KEYS:
            versions.setdefault(k, set()).add(str(f["versions"].get(k, "")))
    disagree = {k: sorted(v) for k, v in versions.items() if len(v) > 1}
    rows = {}
    for f in ok:
        for e in f["evals"]:
            row = rows.setdefault((f["scene"], e["step"]), {m: [] for m in MEASURES} | {"seeds": [], "nvml_peak_mib": []})
            row["seeds"].append(f["seed"])
            row["nvml_peak_mib"].append(f.get("nvml_peak_mib", 0))
            for m in MEASURES:
                row[m].append(e[m])
    table = []
    for (scene, step), row in sorted(rows.items()):
        entry = {"scene": scene, "step": step, "seeds": sorted(row["seeds"])}
        for m in MEASURES:
            entry[m] = aggregate(row[m])
        entry["nvml_peak_mib"] = max(row["nvml_peak_mib"])
        table.append(entry)
    return {"fits": len(fits), "failed": failed, "versions": {k: sorted(v)[0] for k, v in versions.items()},
            "versions_disagree": disagree, "table": table}


def markdown(summary: dict) -> str:
    def cell(a: dict, fmt: str) -> str:
        s = format(a["mean"], fmt)
        return s + (" ± " + format(a["std"], fmt) if "std" in a else "")

    lines = ["| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG (3DGS) | train s | render ms | Gaussians | peak MiB |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in summary["table"]:
        lines.append(f"| {r['scene']} | {r['step']} | {','.join(map(str, r['seeds']))} | {cell(r['psnr'], '.2f')} | "
                     f"{cell(r['ssim'], '.4f')} | {cell(r['lpips_vgg'], '.4f')} | {cell(r['lpips_vgg_3dgs'], '.4f')} | {cell(r['train_seconds'], '.0f')} | "
                     f"{cell(r['render_ms_median'], '.2f')} | {cell(r['gaussians'], '.0f')} | {r['nvml_peak_mib']} |")
    lines.append("")
    lines.append("Versions: " + ", ".join(f"{k} {v}" for k, v in summary["versions"].items()))
    for f in summary["failed"]:
        lines.append(f"FAILED {f['file']}: {f['error']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: summarize.py RUN_DIR", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    summary = summarize(load_fits(run_dir))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / "summary.md").write_text(markdown(summary))
    print(markdown(summary), end="")
    return 1 if summary["failed"] or summary["versions_disagree"] else 0


if __name__ == "__main__":
    sys.exit(main())
