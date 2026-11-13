"""Collects a Phase 0 run's fits into summary.json and summary.md.

    python3 -I summarize.py RUN_DIR [--expect scene:seed ...]

Reads every <scene>-s<seed>.json train_blender.py wrote in RUN_DIR. Per scene
and evaluation step it reports the mean (and, with more than one seed, the
sample standard deviation) of test PSNR, SSIM and LPIPS-VGG, training time,
render time per frame, Gaussian count and peak VRAM. A failed fit is listed
with its error; the evaluations it saved before failing still count, so a
fit killed after 7,000 steps adds to the 7,000-step row only. Every expected
fit with no report is listed as failed. Standard library only. Exit status:
0, or 1 when any fit failed or is missing, or the fits disagree on versions, on the
size or on the recipe's choices (RECIPE_BEFORE_FIELDS: what a report from before a field
existed ran with).
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

FIT_NAME = re.compile(r"^(?P<scene>[a-z]+)-s(?P<seed>\d+)\.json$")
MEASURES = ("psnr", "ssim", "lpips_vgg", "lpips_vgg_3dgs", "train_seconds", "render_ms_median", "gaussians",
            "train_peak_reserved_mib", "eval_peak_reserved_mib")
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


# What a report from before a field existed ran with: gsplat 1.5.3 as released (no resets) and its
# example's recipe. The trainer's defaults have since moved to 3DGS's; these stay.
RECIPE_BEFORE_FIELDS = {"opacity_reset": "none", "opacities_lr": 0.05, "loss_ssim_padding": "valid",
                        "init_colors": "uniform", "init_quats": "random"}


def aggregate(values: list[float]) -> dict:
    out = {"n": len(values), "mean": statistics.fmean(values)}
    if len(values) > 1:
        out["std"] = statistics.stdev(values)
    return out


def summarize(fits: list[dict], expect: list[str] | None = None) -> dict:
    failed = [{"file": f["_file"], "error": f["error"]} for f in fits if "error" in f]
    failed += [{"file": f"{f['scene']}-s{f['seed']}.json", "error": "it did not finish"}
               for f in fits if "error" not in f and f.get("complete") is False]
    have = {f"{f['scene']}:{f['seed']}" for f in fits}
    failed += [{"file": "{}-s{}.json".format(*e.split(":")), "error": "missing"} for e in expect or [] if e not in have]
    versions = {}
    for f in fits:
        if "versions" not in f:
            continue
        for k in VERSION_KEYS:
            versions.setdefault(k, set()).add(str(f["versions"].get(k, "")))
        # The size and the recipe's choices must agree too. A recipe without a field ran before it existed,
        # with the value it had then: gsplat 1.5.3 as released (no resets) and gsplat's example's defaults.
        versions.setdefault("size", set()).add(str(f.get("size", "")))
        for k, before in RECIPE_BEFORE_FIELDS.items():
            versions.setdefault(k, set()).add(str(f.get("recipe", {}).get(k, before)))
    disagree = {k: sorted(v) for k, v in versions.items() if len(v) > 1}
    rows = {}
    for f in fits:
        for e in f.get("evals", []):
            row = rows.setdefault((f["scene"], e["step"]), {m: [] for m in MEASURES} | {"seeds": [], "nvml_peak_mib": []})
            row["seeds"].append(f["seed"])
            row["nvml_peak_mib"].append(f.get("nvml_peak_mib", 0))
            for m in MEASURES:
                row[m].append(e[m])
    # Where the Gaussians sit: the widest any fit of the scene reached at that step.
    extents = {}
    for f in fits:
        for e in f.get("evals", []):
            x = e.get("means_extent", {})
            if "max_abs" in x:
                cur = extents.setdefault((f["scene"], e["step"]), {"max_abs_p": 0.0, "max_abs": 0.0})
                cur["max_abs_p"] = max(cur["max_abs_p"], x["max_abs_p"])
                cur["max_abs"] = max(cur["max_abs"], x["max_abs"])
    table = []
    for (scene, step), row in sorted(rows.items()):
        entry = {"scene": scene, "step": step, "seeds": sorted(row["seeds"])}
        for m in MEASURES:
            entry[m] = aggregate(row[m])
        entry["nvml_peak_mib"] = max(row["nvml_peak_mib"])
        if (scene, step) in extents:
            entry["means_extent"] = extents[(scene, step)]
        table.append(entry)
    return {"fits": len(fits), "failed": failed, "versions": {k: sorted(v)[0] for k, v in versions.items()},
            "versions_disagree": disagree, "table": table}


def markdown(summary: dict) -> str:
    def cell(a: dict, fmt: str) -> str:
        s = format(a["mean"], fmt)
        return s + (" ± " + format(a["std"], fmt) if "std" in a else "")

    lines = ["| scene | step | seeds | PSNR | SSIM | LPIPS-VGG | LPIPS-VGG, 3DGS inputs (secondary) | train s | render ms | Gaussians | peak MiB |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in summary["table"]:
        lines.append(f"| {r['scene']} | {r['step']} | {','.join(map(str, r['seeds']))} | {cell(r['psnr'], '.2f')} | "
                     f"{cell(r['ssim'], '.4f')} | {cell(r['lpips_vgg'], '.4f')} | {cell(r['lpips_vgg_3dgs'], '.4f')} | {cell(r['train_seconds'], '.0f')} | "
                     f"{cell(r['render_ms_median'], '.2f')} | {cell(r['gaussians'], '.0f')} | {r['nvml_peak_mib']} |")
    lines.append("")
    lines.append("Where the Gaussians sit (opacity > 0.05), the widest fit per scene and step:")
    lines.append("")
    lines.append("| scene | step | max \\|p0.1, p99.9\\| over axes | max \\|coordinate\\| |")
    lines.append("| --- | ---: | ---: | ---: |")
    for r in summary["table"]:
        if "means_extent" in r:
            x = r["means_extent"]
            lines.append(f"| {r['scene']} | {r['step']} | {x['max_abs_p']:.3f} | {x['max_abs']:.3f} |")
    lines.append("")
    lines.append("Versions: " + ", ".join(f"{k} {v}" for k, v in summary["versions"].items()))
    for f in summary["failed"]:
        lines.append(f"FAILED {f['file']}: {f['error']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("usage: summarize.py RUN_DIR [--expect scene:seed ...]", file=sys.stderr)
        return 2
    run_dir = Path(argv[0])
    expect = argv[2:] if argv[1:2] == ["--expect"] else None
    if len(argv) > 1 and expect is None:
        print("usage: summarize.py RUN_DIR [--expect scene:seed ...]", file=sys.stderr)
        return 2
    summary = summarize(load_fits(run_dir), expect)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (run_dir / "summary.md").write_text(markdown(summary))
    print(markdown(summary), end="")
    return 1 if summary["failed"] or summary["versions_disagree"] else 0


if __name__ == "__main__":
    sys.exit(main())
