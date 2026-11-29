"""Card memory per pose of the reference's renders, as guardcal asks for them: the diagnosis of a renderchild run
that memcap refuses. Trusted code; run by hand on the node, one card, nothing else on it.

    python3 -I rendermem.py --scene NAME:MESH:MODEL:TESTDIR [--set guardcal] [--views 10] [--seeds 1] [--pool-mib N]
        [--device cuda]

--set picks whose cameras, each tool's own pose set for the reference's tetref renders, whole frames: "guardcal"
(below); "renderqual" (the gate's reference renders: one fresh draw of renderqual.POSES, then every test camera; its
fresh poses are drawn anew each round, so this is one such draw, from POSE_SEED); "test" (every test camera: the set
photobar's score child renders, tetloop.evaluate in its own child, through renderchild here); "bench" (bench's 3 + 24
ring poses, drawn as bench draws them, from POSE_SEED). --views and --seeds apply to "guardcal".

The cameras are guardcal's for the scene (calibrate_scene's): the first --views test cameras (blender.py, 400 x 400;
their photos are not read), then --seeds fresh-pose draws (guardcal.draws: renderqual.POSES from POSE_SEED, the
seed's index and the scene's name). renderchild renders them all with tetref in float32 over its pipe, confined and
under memcap at fitrun.LIMIT_MIB, as guardcal's Runner runs it (guardcal.groups' children), with "memlog" on and its
pool cap (renderchild.POOL_MIB; --pool-mib 0 for none: the child as it was before the cap, to see what the cap
changes), all in one child as a batch renders them (the pipe holds each frame on the card, 1.83 MiB a 400 x 400
pose, in "allocated"). The images are deleted with the work directory; no image, photo or score is read or printed.
Prints one JSON line per pose: {"pose", "class" (test, ring, near or frame), "pairs" (poses.candidate_pairs: the
pose's (pixel, tet) candidates), "start" and "end" (renderchild.memory's MiB: torch's allocated and reserved, their
peaks since the pose began, the card's used), "seconds"}, a pose that began but never ended (the one memcap killed)
with "end" null, then {"result": kind, "why", "nvml_peak_mib", "poses", "ended", "pool_mib", "set"}, and when the child
failed its own "stderr_tail", "stdout_tail" (its stdout.txt) and "child_error". The node check (node/health.sh) is not
run: a failed child is "refused" with its reason, never "infrastructure" for want of the campaign's environment.
Exit status: 0 the batch ran through, 1 it did not, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blender  # noqa: E402
import fitrun  # noqa: E402
import guardcal  # noqa: E402
import poses  # noqa: E402
import renderchild  # noqa: E402
import renderqual  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402


SETS = ("guardcal", "renderqual", "test", "bench")


def cameras(name: str, mesh, test_dir: Path, views: int | None, seeds: int, which: str = "guardcal") -> list:
    """[(class, camera)]: the set's for the scene, in its tool's order."""
    if which == "bench":
        import random
        import bench
        rng = random.Random(guardcal.POSE_SEED)
        return [("ring", guardcal.as_json(poses.ring_pose(rng))) for _ in range(bench.WARMUP + bench.POSES)]
    split = blender.load_split(test_dir, "test", poses.SIZE, with_images=False)
    n = min(len(split.names), (views if which == "guardcal" else None) or len(split.names))
    test = [("test", guardcal.as_json(tetloop.camera(split, i))) for i in range(n)]
    if which == "test":
        return test
    if which == "renderqual":
        import numpy as np
        drawn = poses.draw(np.random.default_rng(guardcal.POSE_SEED), mesh.vertices, mesh.tets, renderqual.POSES)
        return [(c, guardcal.as_json(cam)) for c, cam, _ in drawn["poses"]] + test
    return test + [(c, cam) for d in guardcal.draws(name, mesh, seeds, renderqual.POSES) for c, cam in d]


def lines(memlog: list, cams: list, pairs: list) -> list:
    """One line per pose that began, from the child's memlog lines."""
    rows = {}
    for entry in memlog:
        k = int(entry["pose"])
        row = rows.setdefault(k, {"pose": k, "class": cams[k][0], "pairs": pairs[k], "start": None, "end": None,
                                  "seconds": None})
        mem = {key: entry.get(key) for key in ("allocated", "reserved", "peak_allocated", "peak_reserved", "used")}
        row[entry["at"]] = mem
        if entry["at"] == "end":
            row["seconds"] = entry.get("seconds")
    return [rows[k] for k in sorted(rows)]


def diagnose(name: str, mesh_path: Path, model_path: Path, test_dir: Path, views: int | None, seeds: int,
             pool_mib: int, runner: guardcal.Runner, workdir: Path | None = None, which: str = "guardcal") -> list:
    mesh = tetmesh.load(mesh_path)
    cams = cameras(name, mesh, test_dir, views, seeds, which)
    pairs = [poses.candidate_pairs(mesh.vertices, mesh.tets, cam) for _, cam in cams]
    work = Path(tempfile.mkdtemp(prefix="rendermem-", dir=workdir))
    group = guardcal.GROUP_MIB
    guardcal.GROUP_MIB = float("inf")  # one child for the whole set, as a batch renders it
    try:
        out = work / "frames"
        kind, why, peak = runner.render({"renderer": "tetref", "mesh": str(mesh_path), "params": str(model_path),
                                         "dtype": "float32", "memlog": True, "pool_mib": pool_mib},
                                        [guardcal.HERE, mesh_path, model_path], out, [c for _, c in cams])
        log = out / "memlog.jsonl"
        memlog = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.is_file() else []
    finally:
        guardcal.GROUP_MIB = group
        import bench
        bench.remove(work)
    rows = lines(memlog, cams, pairs)
    tails = {k: v[-2000:] for k, v in (getattr(runner, "last_failure", None) or {}).items()} if kind != "ok" else {}
    return rows + [{"result": kind, "why": why[:1000], **tails, "nvml_peak_mib": peak, "poses": len(cams),
                    "ended": sum(r["end"] is not None for r in rows), "pool_mib": pool_mib, "set": which}]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", required=True, type=guardcal.parse_scene)
    ap.add_argument("--set", default="guardcal", choices=SETS)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--pool-mib", type=int, default=renderchild.POOL_MIB)
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    args = ap.parse_args(argv)
    if args.seeds < 1 or args.views < 1 or args.pool_mib < 0 or args.pool_mib >= fitrun.LIMIT_MIB:
        print(f"rendermem: --seeds and --views of 1 or more, --pool-mib from 0 to under {fitrun.LIMIT_MIB}",
              file=sys.stderr)
        return 2
    fitrun.subreaper()
    # No node check: health.sh needs the campaign's environment, and a failure here is read from the child's words.
    runner = guardcal.Runner(device=args.device, nvml=renderqual.open_nvml(args.device), health=lambda: True)
    name, mesh_path, model_path, test_dir = args.scene
    rows = diagnose(name, mesh_path, model_path, test_dir, args.views, args.seeds, args.pool_mib, runner,
                    which=args.set)
    for row in rows:
        print(json.dumps(row, sort_keys=True), flush=True)
    return 0 if rows[-1]["result"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
