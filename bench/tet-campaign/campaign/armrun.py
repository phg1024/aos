"""The S/D/DP measurement (Ch 15 interventions (a) and (b)): kept candidates through the whole gate's card checks in
three arms, each run by stagerun.py, in the order S D DP DP D S per candidate, then each run's reports compared
with the candidate's first S run's, as equal or unequal only. Eval runs it as a Ray job on the campaign card, pinned
by UUID. Standard library.

    python3 -I -B armrun.py --case NAME=CANDIDATE:BUILD ... --frozen FROZEN --scene NAME:MESH:MODEL ...
        --photos NAME=DIR ... --photo-bar BAR/photo.json --out OUT [--python PY] [--reference DIR]
        [--order S,D,DP,DP,D,S] [--interval 1]

The arms:
- S: the gate as it is: the freeze as given, prepare per scene, every artifact checked at every use.
- D: verify once (b): a copy of the freeze whose freeze.json adds "verify_once": true (OUT/frozen-once: that file,
  and a link to everything else in FROZEN), with the serial gate.
- DP: verify once and the overlap (a): that freeze, and stagerun --overlap (prepare_all.py).

OUT must not exist. In it, per case, <case>/<k>-<arm>/ is one stagerun run (its gate/, host.json, samples.jsonl,
summary.json). compare.json, also printed, holds per run its arm, wall seconds and each check's seconds and exit,
and per report (prepare-<scene>.json, renderqual.json, speed.json) whether it equals the case's first S run's:
- "verdict": the check's exit, and of its report "passed", "reason", "infrastructure", "refused_by", and per scene
  the same and the artifact's hash;
- "stripped": the whole report less what differs between any two runs by design: timings (every *_seconds but the
  budgets, *_ms, "seconds", "ms", "median", "speedup"), renderqual's fresh seed and what it draws from it (per scene
  "psnr", "frames", "guard"; speed's "spot_floors", from those), the freeze's identity ("freeze_sha256", the D
  freeze being another file), and the run's own directory in any path.
Unequal reports name the key paths that differ, never their values: the reports hold hidden scenes' numbers, and
this script prints none. The second S run is the control: a report unequal there differs between two runs of the
same gate, and only its verdict can be compared across arms.

Exit status: 0 if every run went through (whatever the checks decided), 2 on a usage or setup error, 3 if a run did
not go through.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("S", "D", "DP")
ORDER = ("S", "D", "DP", "DP", "D", "S")
BUDGETS = ("budget_seconds", "agent_prepare_seconds")
TIMING = ("seconds", "ms", "median", "speedup")
DRAWN = ("psnr", "frames", "guard")  # renderqual's per-scene rows from the fresh poses
VERDICT = ("passed", "reason", "infrastructure", "refused_by")


def once_freeze(frozen: Path, dest: Path) -> Path:
    """dest: freeze.json as frozen's with "verify_once": true, and a link to each other entry of frozen."""
    dest.mkdir(parents=True)
    values = json.loads((frozen / "freeze.json").read_text())
    values["verify_once"] = True
    (dest / "freeze.json").write_text(json.dumps(values, indent=1, sort_keys=True) + "\n")
    for entry in sorted(frozen.iterdir()):
        if entry.name != "freeze.json":
            (dest / entry.name).symlink_to(entry.resolve())
    return dest


def timing(key: str) -> bool:
    return key not in BUDGETS and (key in TIMING or key.endswith("_seconds") or key.endswith("_ms"))


def strip(value, root: str, name: str = "", depth: int = 0):
    """value less what differs by design between two runs (the module's docstring), root replaced in strings."""
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if timing(k) or k in ("seed", "freeze_sha256", "spot_floors"):
                continue
            if name == "renderqual" and depth == 2 and k in DRAWN:  # report -> scenes -> <scene> -> key
                continue
            out[k] = strip(v, root, name, depth + 1)
        return out
    if isinstance(value, list):
        return [strip(v, root, name, depth + 1) for v in value]
    if isinstance(value, str):
        return value.replace(root, "<run>")
    return value


def verdict(report: dict, exit_code) -> dict:
    out = {"exit": exit_code, **{k: report.get(k) for k in VERDICT}}
    scenes = report.get("scenes")
    if isinstance(scenes, dict):
        out["scenes"] = {n: {k: (r.get(k) if isinstance(r, dict) else None) for k in VERDICT}
                         for n, r in scenes.items()}
        for n, r in scenes.items():  # renderqual's and speed's rows name the artifact they judged
            if isinstance(r, dict) and isinstance(r.get("prepare"), dict):
                out["scenes"][n]["artifact_sha256"] = r["prepare"].get("artifact_sha256")
    if "artifact_sha256" in report:
        out["artifact_sha256"] = report["artifact_sha256"]
    return out


def differing(a, b, path: str = "") -> list:
    """The key paths where a and b differ (names only)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += differing(a.get(k), b.get(k), f"{path}.{k}" if path else str(k)) if k in a and k in b \
                else [f"{path}.{k}" if path else str(k)]
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}[len]"]
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in differing(x, y, f"{path}[{i}]")]
    return [] if a == b else [path or "."]


def reports_of(run: Path, scenes: list) -> list:
    return [*(f"prepare-{s}" for s in scenes), "renderqual", "speed"]


def exits_of(summary: dict, scenes: list) -> dict:
    """Each compared report's exit code: its own check's, or, under the overlap, the prepare check's for a scene."""
    rows = {r["check"]: r.get("exit") for r in summary.get("checks", [])}
    return {name: rows.get(name, rows.get("prepare")) for name in reports_of(Path(), scenes)}


def compare(base: Path, run: Path, scenes: list, base_summary: dict, summary: dict) -> dict:
    out = {}
    base_exits, exits = exits_of(base_summary, scenes), exits_of(summary, scenes)
    for name in reports_of(run, scenes):
        try:
            a = json.loads((base / "gate" / f"{name}.json").read_text())
            b = json.loads((run / "gate" / f"{name}.json").read_text())
        except (OSError, ValueError):
            out[name] = {"verdict": "missing", "stripped": "missing"}
            continue
        va, vb = verdict(a, base_exits[name]), verdict(b, exits[name])
        sa, sb = strip(a, str(base), name), strip(b, str(run), name)
        row = {"verdict": "equal" if va == vb else "unequal", "stripped": "equal" if sa == sb else "unequal"}
        if va != vb:
            row["verdict_differs"] = differing(va, vb)[:20]
        if sa != sb:
            row["stripped_differs"] = differing(sa, sb)[:20]
        out[name] = row
    return out


def parse_case(text: str) -> tuple:
    name, _, rest = text.partition("=")
    candidate, _, build = rest.partition(":")
    if not (name and candidate and build) or "/" in name:
        raise argparse.ArgumentTypeError(f"--case NAME=CANDIDATE:BUILD, not {text!r}")
    return name, candidate, build


def main(argv=None, runner=subprocess.run) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", action="append", required=True, type=parse_case)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", action="append", required=True)
    ap.add_argument("--photos", action="append", required=True)
    ap.add_argument("--photo-bar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--reference")
    ap.add_argument("--order", default=",".join(ORDER))
    ap.add_argument("--interval", default="1")
    args = ap.parse_args(argv)
    order = args.order.split(",")
    if not order or order[0] != "S" or any(a not in ARMS for a in order):
        print(f"armrun: --order is arms from {','.join(ARMS)}, the first S", file=sys.stderr)
        return 2
    names = [c[0] for c in args.case]
    if len(set(names)) != len(names):
        print("armrun: a case is given twice", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists() or out.is_symlink():
        print(f"armrun: {out} exists", file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    out = out.resolve()
    frozen = Path(args.frozen).resolve()
    once = once_freeze(frozen, out / "frozen-once")
    scenes = [s.split(":", 1)[0] for s in args.scene]
    common = [a for s in args.scene for a in ("--scene", s)] + [a for p in args.photos for a in ("--photos", p)] + \
        ["--photo-bar", args.photo_bar, "--python", args.python, "--interval", args.interval] + \
        (["--reference", args.reference] if args.reference else [])
    result = {"order": order, "cases": {}}
    status = 0
    for name, candidate, build in args.case:
        case = {"runs": []}
        result["cases"][name] = case
        base = base_summary = None
        for k, arm in enumerate(order):
            run = out / name / f"{k}-{arm}"
            argv_run = [args.python, "-I", "-B", str(HERE / "stagerun.py"), "--candidate", candidate, "--build", build,
                        "--frozen", str(once if arm != "S" else frozen), *common, "--out", str(run),
                        *(["--overlap"] if arm == "DP" else [])]
            done = runner(argv_run, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, env=os.environ)
            row = {"run": run.name, "arm": arm, "exit": done.returncode}
            try:
                summary = json.loads((run / "summary.json").read_text())
            except (OSError, ValueError):
                summary = None
            if done.returncode != 0 or summary is None:
                status = 3
                case["runs"].append(row)
                continue
            row["wall_seconds"] = summary["wall_seconds"]
            row["checks"] = {c["check"]: {"seconds": c["seconds"], "exit": c["exit"]} for c in summary["checks"]}
            if base is None:
                base, base_summary = run, summary
            else:
                row["against"] = base.name
                row["reports"] = compare(base, run, scenes, base_summary, summary)
            case["runs"].append(row)
        walls = {}
        for r in case["runs"]:
            if "wall_seconds" in r:
                walls.setdefault(r["arm"], []).append(r["wall_seconds"])
        case["wall_seconds"] = {a: sorted(w) for a, w in walls.items()}
    text = json.dumps(result, indent=1) + "\n"
    (out / "compare.json").write_text(text)
    sys.stdout.write(text)
    return status


if __name__ == "__main__":
    sys.exit(main())
