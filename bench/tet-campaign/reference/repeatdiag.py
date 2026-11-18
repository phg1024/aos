"""The data for renderqual's repeat (its check 6): each candidate built here, then renderqual's own check run
on it, as the gate runs it, but with the repeat recorded and not judged (floor None) and the fixed poses also
rendered by the reference. It picks REPEAT's poses and floor: an exact candidate's pairs against a defective
one's (tet-4 round 7's slot drain). Not a gate check; run by hand on the node, one card, nothing else on it.

    python3 -I repeatdiag.py --candidate LABEL=DIR [--candidate ...] --frozen DIR --scene NAME:MESH:MODEL ...
        [--runs N] [--seed S] [--counts RING:NEAR:FRAME] [--repeat-seed R] --out OUT.json

--seed replays a gate's draw as the fresh poses between the two renders (a round's renderqual.json has it);
without it each run draws fresh. --counts and --repeat-seed set the fixed poses (renderqual.REPEAT's by
default). Each run is a new renderqual check: its own prepare and children. OUT holds, per candidate, its build
and every run's report, and "summary": per candidate and scene, per fixed pose (its class and candidate pair
count), the least repeat PSNR over the runs and the least PSNR of either render against the reference; and
per candidate the least repeat PSNR anywhere and the fresh poses' worst PSNR. Exit status: 0 written, 1 a
build or a check failed (the report says which), 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import renderqual  # noqa: E402


def summarize(runs: list) -> dict:
    scenes = {}
    for report in runs:
        for name, row in (report.get("scenes") or {}).items():
            scene = scenes.setdefault(name, {"fresh_worst": None, "poses": []})
            worst = (row.get("psnr") or {}).get("worst")
            if worst is not None:
                scene["fresh_worst"] = worst if scene["fresh_worst"] is None else min(scene["fresh_worst"], worst)
            for k, frame in enumerate((row.get("repeat") or {}).get("frames") or []):
                if k == len(scene["poses"]):
                    scene["poses"].append({"class": frame["class"], "pairs": frame["pairs"], "repeat": None,
                                           "reference": None, "errors": 0})
                pose = scene["poses"][k]
                if "error" in frame:
                    pose["errors"] += 1
                    continue
                pose["repeat"] = frame["psnr"] if pose["repeat"] is None else min(pose["repeat"], frame["psnr"])
                least = min(frame.get("reference") or [frame["psnr"]])
                pose["reference"] = least if pose["reference"] is None else min(pose["reference"], least)
    repeats = [p["repeat"] for s in scenes.values() for p in s["poses"] if p["repeat"] is not None]
    fresh = [s["fresh_worst"] for s in scenes.values() if s["fresh_worst"] is not None]
    return {"repeat_worst": min(repeats) if repeats else None, "fresh_worst": min(fresh) if fresh else None,
            "scenes": scenes}


def run(candidates: list, frozen: Path, scenes: list, runs: int, seed, repeat: dict, check=renderqual.check,
        build=None, workdir: Path | None = None) -> dict:
    """candidates: [(label, dir)]; scenes: [(name, mesh, model)]."""
    if build is None:
        import build as builder
        build = builder.build
    out = {"repeat": repeat, "seed": seed, "runs": runs, "candidates": {}, "summary": {}, "passed": True}
    for label, candidate in candidates:
        work = Path(tempfile.mkdtemp(prefix=f"repeatdiag-{label}-", dir=workdir))
        try:
            built = build(candidate, work / "build")
            entry = out["candidates"][label] = {"candidate": str(candidate), "build": built, "runs": []}
            if not built.get("passed"):
                out["passed"] = False
                continue
            for _ in range(runs):
                report = check(candidate, work / "build", frozen, scenes, seed=seed, repeat=repeat, workdir=work)
                entry["runs"].append(report)
                out["passed"] = out["passed"] and bool(report.get("passed"))
            out["summary"][label] = summarize(entry["runs"])
        finally:
            import bench
            bench.remove(work)  # the build's copy is read-only
    return out


def parse_candidate(text: str) -> tuple:
    label, path = text.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("LABEL=DIR")
    return label, Path(path)


def parse_counts(text: str) -> dict:
    ring, near, frame = (int(v) for v in text.split(":"))
    return {"ring": ring, "near": near, "frame": frame}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", action="append", default=[], type=parse_candidate)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", action="append", default=[], type=renderqual.parse_scene)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--counts", type=parse_counts)
    ap.add_argument("--repeat-seed", type=int)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if not args.candidate or not args.scene or args.runs < 1:
        print("repeatdiag: at least one --candidate and --scene, and --runs of 1 or more", file=sys.stderr)
        return 2
    repeat = dict(renderqual.REPEAT, floor=None, reference=True)
    if args.counts is not None:
        repeat["counts"] = args.counts
    if args.repeat_seed is not None:
        repeat["seed"] = args.repeat_seed
    import fitrun
    fitrun.subreaper()
    out = run(args.candidate, Path(args.frozen), args.scene, args.runs, args.seed, repeat)
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
