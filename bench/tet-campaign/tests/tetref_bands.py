"""tetref's bands for guardcal's poses of a scene: which frames the pair budget cuts, and (--time, on the card) what
counting the pairs per row costs against a frame. Run by hand on the node; no image, photo or score is kept or
printed.

    python3 -I tetref_bands.py --scene NAME:MESH:MODEL:TESTDIR [--set guardcal] [--views 10] [--seeds 1] [--budget N]
    python3 -I tetref_bands.py --scene ... --time --out FILE [--cap-mib 7600] [--repeats 3]

The poses are rendermem.py's --set (guardcal's by default: the first --views test cameras, then --seeds fresh-pose
draws; "bench" is bench's ring poses, "test" every test camera, "renderqual" the gate's). For each,
tetref.vectorized's screen boxes and bands(), one JSON line: {"pose", "class", "pairs" (the frame's candidate pairs),
"fixed_max" (the largest fixed CHUNK_ROWS band's pairs), "bands" (after the cut), "cut_max" (the largest cut band's
pairs), "cut": whether the budget cut any band}; then {"budget", "chunk_rows", "poses", "cut": [poses cut],
"timed_classes_cut": [test or ring poses cut]}. The test and ring poses should be uncut: their frames are then bit
for bit the fixed bands' (bench times ring poses).

Without --time it runs on the CPU and renders nothing. With --time it is card_start2's parent (the child under
memcap's NVML watch at --cap-mib, CUDA_VISIBLE_DEVICES one card's UUID, as Ray sets it; torch's pool capped at
--cap-mib less renderchild.CONTEXT_MIB) and the child, on the card, also renders each test and ring pose with tetref
in float32 under no_grad at the budget (one frame first, untimed) and adds to its line "row_pairs_s" and "frame_s"
(the medians of --repeats, the card synchronized around each) and "row_pairs_share" (their ratio); the summary adds
"row_pairs_share_max". The report goes to --out; the images are dropped.
Exit status: 0 no test or ring pose is cut (and with --time the child ran under the cap), 1 otherwise, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))
sys.path.insert(0, str(HERE))

import guardcal  # noqa: E402
import rendermem  # noqa: E402
import tetmesh  # noqa: E402

TIMED = ("test", "ring")


def survey(args, device: str, timing: bool) -> dict:
    import torch
    import tetloop
    import tetref
    from tetref import vectorized as V

    name, mesh_path, model_path, test_dir = args.scene
    mesh = tetmesh.load(mesh_path)
    cams = rendermem.cameras(name, mesh, test_dir, args.views, args.seeds, args.set)
    prepared = tetref.prepare(mesh.vertices, mesh.tets, dtype=torch.float32, device=device)
    params = None
    if timing:
        arrays, _ = tetloop.load_model(model_path)
        params = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in arrays.items()}

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def timed(fn):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        return time.perf_counter() - t

    rows, cut, bad = [], [], []
    with torch.no_grad():
        for k, (cls, cam) in enumerate(cams):
            W, H = int(cam["width"]), int(cam["height"])
            boxes = V.screen_boxes(prepared, torch.as_tensor(cam["w2c"], dtype=torch.float64, device=device),
                                   torch.as_tensor(cam["K"], dtype=torch.float64, device=device), W, H)
            per_row = V.row_pairs(*boxes, H)
            fixed = V.bands(*boxes, H, V.CHUNK_ROWS, None)
            cuts = V.bands(*boxes, H, V.CHUNK_ROWS, args.budget)
            row = {"pose": k, "class": cls, "pairs": sum(per_row), "fixed_max": max(sum(per_row[a:b]) for a, b in fixed),
                   "bands": len(cuts), "cut_max": max(sum(per_row[a:b]) for a, b in cuts), "cut": cuts != fixed}
            if timing and cls in TIMED:
                camera = {"w2c": cam["w2c"], "K": cam["K"], "width": W, "height": H}
                tetref.render(prepared, params, camera, pair_budget=args.budget)  # untimed first frame
                counts = [timed(lambda: V.row_pairs(*boxes, H)) for _ in range(args.repeats)]
                frames = [timed(lambda: tetref.render(prepared, params, camera, pair_budget=args.budget))
                          for _ in range(args.repeats)]
                row.update(row_pairs_s=round(statistics.median(counts), 6), frame_s=round(statistics.median(frames), 6))
                row["row_pairs_share"] = round(row["row_pairs_s"] / row["frame_s"], 5)
            print(json.dumps(row, sort_keys=True), flush=True)
            rows.append(row)
            if row["cut"]:
                cut.append(k)
                if cls in TIMED:
                    bad.append(k)
    summary = {"set": args.set, "budget": args.budget, "chunk_rows": V.CHUNK_ROWS, "poses": len(cams), "cut": cut,
               "timed_classes_cut": bad}
    shares = [r["row_pairs_share"] for r in rows if "row_pairs_share" in r]
    if shares:
        summary["row_pairs_share_max"] = max(shares)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return {"rows": rows, "summary": summary, "passed": not bad}


def build_parser() -> argparse.ArgumentParser:
    from tetref import vectorized as V
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene", required=True, type=guardcal.parse_scene)
    ap.add_argument("--set", default="guardcal", choices=rendermem.SETS)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--budget", type=int, default=V.PAIR_BUDGET)
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cap-mib", type=float, default=7600.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--child-out", type=Path, help=argparse.SUPPRESS)
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.views < 1 or args.seeds < 1 or args.budget < 1 or args.repeats < 1:
        print("tetref_bands: --views, --seeds, --budget and --repeats of 1 or more", file=sys.stderr)
        return 2
    if not args.time:
        return 0 if survey(args, "cpu", False)["passed"] else 1
    if args.out is None or not 0 < args.cap_mib <= 8000:
        print("tetref_bands: --time needs --out, and --cap-mib in (0, 8000], the card's guard", file=sys.stderr)
        return 2
    if args.child_out is None:
        import card_start2
        return card_start2.parent(args, argv, script=__file__, label="tetref_bands")
    import torch
    import renderchild
    renderchild.cap_pool(torch, "cuda", args.cap_mib - renderchild.CONTEXT_MIB)
    report = survey(args, "cuda", True)
    report["device"] = torch.cuda.get_device_name(0)
    args.child_out.write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
