"""Gate check `prepare-<scene>` (Part 2): the candidate's prepare on one scene's fitted model, once, with the
gate's budget, and the artifact kept for every later check. renderqual and bench (--prepared) judge and time
this artifact, the driver keeps it by its hash, and a re-gate or the post-hoc grade judges the kept copy: nothing
prepares the round's candidate twice.

    python3 -I prepare.py --candidate DIR --build DIR --frozen DIR --scene NAME:MESH:MODEL --out DIR
        [--device cuda] [--report OUT.json]

In order: the build must be the candidate's (build.verify) and the mesh and model the freeze's; the candidate's
prepare runs in preparechild.py (childrun.prepare: confined, with the card and no network, watched by memcap),
told its budget (model["seconds"], freeze.json prepare_seconds, an hour) and killed past it, which refuses the
candidate; its scratch is its own directory, removed after; the artifact must pass artifact.check (the Part 2
format, no larger than the freeze's artifact.max_bytes for the scene), and its arrays are then written afresh to
OUT (artifact.resave: no byte of the child's files is kept), checked again, made read-only and hashed
(refcommon.tree_hash). The report: {"check", "scene", "passed", "reason", "infrastructure", "prepare_seconds",
"budget_seconds", "artifact": {tets, vertices, bytes, max_bytes, face_neighbours_mean, mesh_sha256},
"artifact_dir", "artifact_sha256", "candidate_sha256", "build_sha256"}: the artifact bound to the candidate and
the build (build.json's sha256) that made it, which renderqual and bench hold it to. A child failure the parent reads as the infrastructure's is
reported as "infrastructure". The check is a child subreaper, as renderqual is.

Agents' runs prepare in renderqual and bench themselves (prepare_scene), with the short budget; prepared()
reads this check's report back for the gate's renderqual and speed, holding the artifact to its hash.
Exit status: 0 pass, 1 fail.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import artifact  # noqa: E402
import childrun  # noqa: E402
import landlock  # noqa: E402
import refcommon  # noqa: E402
import stagetimes  # noqa: E402
import tetmesh  # noqa: E402

HERE = Path(__file__).resolve().parent


def freeze(frozen: Path) -> dict:
    """freeze.json, with its sha256 as "sha256"."""
    data = (Path(frozen) / "freeze.json").read_bytes()
    return {**json.loads(data), "sha256": refcommon.file_sha256(Path(frozen) / "freeze.json")}


def max_bytes(values: dict, name: str) -> int:
    return int(values["artifact"]["max_bytes"][name])


def verify_once(values: dict) -> bool:
    """freeze.json "verify_once": each artifact's bytes judged by artifact.check once a gate (the default, absent:
    as before, checked again after resave and at every later use). Under it, prepare checks the child's files in
    full, then holds the resaved copy to the checked arrays (artifact.rewritten), and prepared() holds an artifact
    to its hash and relies on the pass its report, made under this freeze, records."""
    return values.get("verify_once") is True


def checked_under(values: dict) -> str | None:
    """prepared()'s checked_under for a freeze: its sha256 under verify once, else None (a full check)."""
    return values["sha256"] if verify_once(values) else None


def frozen_inputs(name: str, mesh_path: Path, model_path: Path, values: dict) -> str | None:
    """Why the mesh or model is not the freeze's scene, or None."""
    want = values["scenes"].get(name) or {}
    if tetmesh.load(mesh_path).meta["sha256"] != want.get("mesh_sha256"):
        return f"{mesh_path} is not the freeze's {name} mesh"
    if refcommon.file_sha256(model_path) != want.get("model_sha256"):
        return f"{model_path} is not the freeze's {name} model"
    return None


def remove(path: Path) -> None:
    import bench
    bench.remove(path)


def binding(candidate: Path, build_dir: Path) -> dict:
    """What a prepare report is bound to: the candidate's tree hash and its build's build.json."""
    return {"candidate_sha256": refcommon.tree_hash(candidate),
            "build_sha256": refcommon.file_sha256(Path(build_dir) / "build.json")}


def prepare_scene(name: str, mesh_path: Path, model_path: Path, build_dir: Path, out: Path, seconds: float,
                  limit_bytes: int, device: str, confine, python: str, nvml, health, gpu,
                  workdir: Path | None = None, candidate: Path | None = None, once: bool = False) -> dict:
    """The candidate's prepare of one scene, its artifact checked and written afresh to out, read-only:
    {"passed", "reason", ["infrastructure"], "prepare_seconds", "budget_seconds", "artifact", "artifact_dir",
    "artifact_sha256", "candidate_sha256", "build_sha256"}. once (verify once): the copy is held to the arrays the
    check read (artifact.rewritten) in place of a second check; its verdict and report are the same."""
    lap = stagetimes.laps(part="prepare_scene", scene=name)
    row = {"passed": False, "reason": "", "prepare_seconds": None, "budget_seconds": seconds,
           **(binding(candidate, build_dir) if candidate is not None else {})}
    lap("binding")

    def failed(reason: str, infrastructure: bool = False) -> dict:
        return {**row, "reason": reason, **({"infrastructure": reason} if infrastructure else {})}

    work = Path(tempfile.mkdtemp(prefix=f".prepare-{name}-", dir=workdir or out.parent))
    try:
        (work / "artifact").mkdir()
        run = childrun.prepare(python, {"build": str(build_dir), "mesh": str(mesh_path), "params": str(model_path),
                                        "device": device, "out": str(work), "artifact": str(work / "artifact")},
                               [HERE, build_dir, mesh_path, model_path], work, gpu, nvml, confine, seconds)
        lap("child")
        row["prepare_seconds"] = run.get("prepare_seconds")
        row["prepare"] = {k: run.get(k) for k in ("status", "killed_by_parent", "seconds")}
        kind, reason = childrun.classify(run, health)
        if kind != "ok":
            return failed(f"prepare: {reason}", kind == "infrastructure")
        check = artifact.check(work / "artifact", limit_bytes)
        lap("check")
        row["artifact"] = {k: v for k, v in check.items() if k not in ("passed", "reason")}
        if not check["passed"]:
            return failed(f"artifact: {check['reason']}")
        try:
            artifact.resave(work / "artifact", out)
        except (OSError, ValueError) as e:
            return failed(f"artifact: not written afresh: {e}")
        lap("resave")
        if once:
            why = artifact.rewritten(work / "artifact", out)
            again = {"passed": why is None, "reason": why or ""}
        else:
            again = artifact.check(out, limit_bytes)
        lap("check_again")
        if not again["passed"]:
            return failed(f"artifact: written afresh: {again['reason']}")
        refcommon.read_only(out)
        sha = refcommon.tree_hash(out)
        lap("tree_hash")
        return {**row, "passed": True, "artifact_dir": str(out), "artifact_sha256": sha}
    finally:
        remove(work)
        lap("cleanup")


def prepared(name: str, report_path: Path, limit_bytes: int, candidate: Path | None = None,
             build_dir: Path | None = None, checked_under: str | None = None) -> tuple:
    """(the artifact's directory, the row renderqual and bench keep) from a prepare check's report; ValueError
    unless it passed for this scene, was made from this candidate (and, unless it is a kept artifact a re-gate
    hands over, this build), and its artifact still hashes as it says and passes the format check. checked_under
    (verify once: the freeze's sha256): a report made under that freeze is bound to bytes its own check passed,
    so the artifact held to its hash is not checked again; any other report (none, another freeze's) is."""
    lap = stagetimes.laps(part="prepared", scene=name)
    report = json.loads(Path(report_path).read_text())
    if report.get("scene") != name or not report.get("passed"):
        raise ValueError(f"{report_path} is not a passed prepare of {name}")
    lap("read_report")
    if candidate is not None:
        bound = binding(candidate, build_dir)
        lap("binding")
        if report.get("candidate_sha256") != bound["candidate_sha256"]:
            raise ValueError(f"{name}'s artifact was prepared from another candidate")
        if not report.get("kept") and report.get("build_sha256") != bound["build_sha256"]:
            raise ValueError(f"{name}'s artifact was prepared by another build")
    out = Path(report["artifact_dir"])
    got = refcommon.tree_hash(out)
    lap("tree_hash")
    if got != report.get("artifact_sha256"):
        raise ValueError(f"{name}'s artifact hashes to {got[:12]}, not its prepare's {str(report.get('artifact_sha256'))[:12]}")
    if checked_under is None or report.get("freeze_sha256") != checked_under:
        check = artifact.check(out, limit_bytes)
        lap("check")
        if not check["passed"]:
            raise ValueError(f"{name}'s artifact: {check['reason']}")
    row = {k: report.get(k) for k in ("prepare_seconds", "budget_seconds", "artifact", "artifact_sha256", "kept")}
    return out, row


def node_healthy() -> bool:
    import renderqual
    return renderqual.node_healthy()


def check(candidate: Path, build_dir: Path, frozen: Path, scene: tuple, out: Path, device: str = "cuda",
          confine=landlock.confine, python: str = sys.executable, nvml=None, health=node_healthy) -> dict:
    name, mesh_path, model_path = scene
    lap = stagetimes.laps(part="check", scene=name)
    report = {"check": f"prepare-{name}", "scene": name, "passed": False, "reason": "", "infrastructure": None}
    try:
        values = freeze(frozen)
        report["freeze_sha256"] = values["sha256"]
        why = frozen_inputs(name, Path(mesh_path), Path(model_path), values)
        lap("frozen_inputs")
        if why:
            return {**report, "reason": why}
        import build
        build.verify(build_dir, candidate)
        lap("build_verify")
        if Path(out).exists() or Path(out).is_symlink():
            return {**report, "reason": f"{out} exists"}
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES") if device == "cuda" else None
        if nvml is None and device == "cuda":
            import memcap
            nvml = memcap.Nvml()
        lap("nvml")
        row = prepare_scene(name, Path(mesh_path).resolve(), Path(model_path).resolve(), Path(build_dir).resolve(),
                            Path(out), float(values["prepare_seconds"]), max_bytes(values, name), device, confine,
                            python, nvml, health, gpu, candidate=Path(candidate), once=verify_once(values))
    except (OSError, KeyError, ValueError) as e:
        return {**report, "reason": f"cannot start: {type(e).__name__}: {e}"}
    except Exception as e:  # noqa: BLE001 - the gate needs a report, not a traceback
        return {**report, "reason": f"{type(e).__name__}: {e}", "infrastructure": f"{type(e).__name__}: {e}"}
    return {**report, **row, "infrastructure": row.get("infrastructure")}


def main(argv=None) -> int:
    import renderqual
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--scene", required=True, type=renderqual.parse_scene)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--report")
    args = ap.parse_args(argv)
    refcommon.stderr_to_log(args.report)
    import fitrun
    fitrun.subreaper()
    report = check(Path(args.candidate), Path(args.build), Path(args.frozen), args.scene, Path(args.out),
                   args.device)
    refcommon.report_to(report, args.report)
    stagetimes.write(args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
