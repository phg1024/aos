"""Card test for reference/start2 on the per-vertex layout (decision 25's reference) and the per-tet one: start2's
frames against tetref's on reference-sized meshes, under an NVML memory cap, with a timing line. For the node's
campaign GPU; never on the Mac (test_start2.py is the CPU side).

    python3 -I card_start2.py --build BUILD --scene NAME:MESH.npz:MODEL.npz [--scene ...] --out REPORT.json
        [--cap-mib 7600] [--vertex-culls 0] [--seed 0] [--ring 4] [--near 4] [--frame 2]
        [--timed 12] [--ref-timed 2] [--ref-chunk-rows 64] [--ref-pair-budget 10000000]

BUILD is build.py's --out for reference/start2 (its tetcand and the tetcand_fast module). MODEL is a tetloop
model file in the vertex layout (vertex_log_density [V], vertex_sh [V, 4, 3]); the per-tet layout is a bake of it
made here (tet_bake: each tet's density the exp of its corners' mean clamped log density, its SH their mean), so
both layouts run on the same mesh and poses.

The parent runs one child per invocation, in its own session, watched by memcap.Watch on the card
CUDA_VISIBLE_DEVICES names (a UUID, as on the node; the parent refuses to run without one): over --cap-mib
(default 7600, under the card's 8000 MiB guard) the child's process group is killed and the run fails. The child
also caps torch's caching allocator at the same figure less CONTEXT_MIB. A foreign compute process on the card
during the run is reported as "card busy" (not measured on an idle card).

Per scene, for each group (the vertex layout, then the per-tet bake), the child first renders the poses
(poses.draw: ring, near, frame) through tetref in float32 under no_grad on the uncompacted model, once: each pose
at the largest chunk_rows (--ref-chunk-rows, halved) whose bands hold at most --ref-pair-budget candidate pairs
(ref_chunk_rows), so the reference's own frame stays inside the cap on a mesh of millions of tets. Then the rows:
start2 loaded (prepare, load) with its CULL_TAU_VERTEX set to each --vertex-culls value in turn ("vertex@<cull>";
start2 ships 0, no cull, and that is the default), and once on the bake at its own CULL_TAU ("tet"). Each row
records the tets the cull kept and whether the card's kernels for the layout were made, renders every pose twice
(the repeat), and is judged against the group's tetref frames. start2's fuse_bands is wrapped to count the bands the
card served, the bands it flagged to the PyTorch path, and any frame it failed: a frame the card did not run passes
nothing.

Per frame (renderdiff.compare_frame, both clamped to [0, 1]): psnr, max_abs and bad_fraction against tetref's
frame, held to renderdiff's own render-equality floor and ceilings (PSNR_FLOOR_MIN, CEILINGS); float32, finite,
the shape; the repeat must match to REPEAT_ATOL. The timing line: the median ms of --timed ring frames through
start2 (each synchronised) per row, and of --ref-timed through tetref per group, and their ratio.

The report (--out, JSON): per scene the reference's chunk rows, ms and peak memory per group; per row the cull,
the card's band counts, per pose the metrics, the worst of each class, the timing, the peak reserved memory,
"problems" and "passed"; the rows that passed; the run's memcap result. A scene passes when start2's shipped
row (vertex@<CULL_TAU_VERTEX>, vertex@0) and the tet row pass; any other cull rows are a sweep (S6's picked the
threshold), judged the same way. Exit status: 0 pass, 1 fail, 2 refused (bad arguments, no cap).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "reference"))

CAP_MIB = 7600  # under the card's 8000 MiB guard
# Kept outside torch's pool for the CUDA context, the extension and cuBLAS (232 MiB on the campaign GPU, fit.py's
# OVERHEAD_FALLBACK_MIB) and margin under the NVML watch. The caching allocator lets its reserved pool grow to the
# fraction before it frees cached blocks (it frees them and retries rather than fail), so on a mesh of millions of
# tets reserved sits near the fraction at the peaks, and the watch must not see that plus the context as over.
CONTEXT_MIB = 1000
REPEAT_ATOL = 1e-6
VERTEX_CULLS = (0.0,)  # --vertex-culls: start2's CULL_TAU_VERTEX for each vertex row (0 ships; S6 swept 1e-3..0)
DEVICE = "cuda"  # the card (test_start2's smoke test runs the flow on the CPU with the card calls stubbed)
REF_PAIR_BUDGET = 10_000_000  # tetref's candidate pairs per band at most (ref_chunk_rows), a few GB of its tensors


def tet_bake(tets: np.ndarray, vertex_log_density: np.ndarray, vertex_sh: np.ndarray) -> dict:
    """A per-tet model of a vertex one on the same mesh: density [T] the raw density whose softplus is the exp of the
    corners' mean clamped log density, sh [T, 4, 3] the corners' mean, float32. Only a control for the card test:
    the same mesh and poses through start2's per-tet path."""
    from tetref import spec
    logs = np.clip(np.asarray(vertex_log_density, np.float64), -spec.LOG_MAX, spec.LOG_MAX)[tets].mean(1)
    sigma = np.exp(logs)
    # softplus_inverse(y) = y + log(-expm1(-y)), vectorised; exact enough in float64 for y in [e^-30, e^30].
    raw = sigma + np.log(-np.expm1(-sigma))
    sh = np.asarray(vertex_sh, np.float32)[tets].mean(1, dtype=np.float64)  # [T, 4, 4, 3] float32 at most
    return {"density": raw.astype(np.float32), "sh": sh.astype(np.float32)}


def judge_frame(m: dict, repeat_diff: float) -> list:
    """The reasons a frame fails, from renderdiff.compare_frame's metrics plus the dtype and the repeat."""
    import renderdiff
    if "error" in m:
        return [m["error"]]
    out = []
    if m.get("dtype") != "float32":
        out.append(f"dtype {m.get('dtype')}")
    if m["psnr"] < renderdiff.PSNR_FLOOR_MIN:
        out.append(f"psnr {m['psnr']:.2f} under {renderdiff.PSNR_FLOOR_MIN}")
    for k, ceiling in renderdiff.CEILINGS.items():
        if m[k] > ceiling:
            out.append(f"{k} {m[k]:.3g} over {ceiling}")
    if not repeat_diff <= REPEAT_ATOL:
        out.append(f"repeat differs by {repeat_diff:.3g}")
    return out


def worst(rows: list) -> dict:
    """Per class, the worst psnr, max_abs and bad_fraction of its frames."""
    out = {}
    for r in rows:
        m = r["metrics"]
        if "error" in m:
            continue
        w = out.setdefault(r["class"], {"psnr": math.inf, "max_abs": 0.0, "bad_fraction": 0.0})
        w["psnr"] = min(w["psnr"], m["psnr"])
        w["max_abs"] = max(w["max_abs"], m["max_abs"])
        w["bad_fraction"] = max(w["bad_fraction"], m["bad_fraction"])
    return out


def parse_culls(text: str) -> tuple:
    try:
        culls = tuple(float(x) for x in text.split(","))
    except ValueError:
        culls = ()
    if not culls or not all(c >= 0 and math.isfinite(c) for c in culls) or len(set(culls)) != len(culls):
        raise argparse.ArgumentTypeError(f"--vertex-culls is distinct thresholds >= 0, comma separated, not {text!r}")
    return culls


def parse_scene(text: str) -> tuple:
    parts = text.split(":")
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError(f"--scene is NAME:MESH:MODEL, not {text!r}")
    return parts[0], Path(parts[1]), Path(parts[2])


# --- the child: everything on the card ----------------------------------------------------------------------------

class BandCounter:
    """Wraps start2's fast.fuse_bands: counts the frames it ran, the bands it served and flagged, and its failures
    (re-raised, so start2 falls back as it would)."""

    def __init__(self, fast):
        self.fast, self.original = fast, fast.fuse_bands
        self.frames = self.served = self.flagged = 0
        self.errors = []

    def __call__(self, *a, **kw):
        try:
            image, flags = self.original(*a, **kw)
        except Exception as e:  # noqa: BLE001 - recorded, then start2's own fallback runs
            self.errors.append(f"{type(e).__name__}: {e}"[:300])
            raise
        self.frames += 1
        self.flagged += sum(bool(f) for f in flags)
        self.served += sum(not f for f in flags)
        return image, flags

    def take(self) -> dict:
        out = {"frames": self.frames, "served": self.served, "flagged": self.flagged, "errors": self.errors[:5]}
        self.frames = self.served = self.flagged = 0
        self.errors = []
        return out


def vertex_cull_attr(tetcand) -> str:
    """start2's vertex-layout threshold: CULL_TAU_VERTEX, or CULL_TAU in a start2 from before it had its own."""
    return "CULL_TAU_VERTEX" if hasattr(tetcand, "CULL_TAU_VERTEX") else "CULL_TAU"


def synced_ms(fn, torch) -> float:
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) * 1e3


def ref_chunk_rows(vertices: np.ndarray, tets: np.ndarray, camera: dict, budget: int, most: int) -> int:
    """The largest chunk_rows (most, halved down to 1) whose every band of the frame holds at most budget candidate
    pairs, from the pairs per row (each tet's box width over its rows, as poses.candidate_pairs counts them), so
    tetref's own frame stays well inside the cap on a mesh of millions of tets. 1 when even one row is over."""
    import poses as poses_mod
    H = int(camera["height"])
    _, (c0, c1, r0, r1) = poses_mod.screen_boxes(vertices, tets, camera)
    width = np.clip(c1 - c0 + 1, 0, None)
    ok = (width > 0) & (r1 >= r0)
    per_row = np.zeros(H + 1, np.float64)
    np.add.at(per_row, r0[ok].astype(np.int64), width[ok])
    np.add.at(per_row, r1[ok].astype(np.int64) + 1, -width[ok])
    per_row = np.cumsum(per_row)[:H]
    rows = max(1, int(most))
    while rows > 1:
        bands = [per_row[i:i + rows].sum() for i in range(0, H, rows)]
        if max(bands) <= budget:
            break
        rows //= 2
    return rows


def ref_frames(tetref, model, keys, drawn, timed, args, torch, mesh) -> dict:
    """tetref's frames (float32, no_grad, on the uncompacted model) for the drawn poses, each at ref_chunk_rows, its
    median ms on the timed ring poses, and its peak allocated memory."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    out = {"images": [], "chunk_rows": []}
    with torch.no_grad():
        dev = model["vertices"].device
        ref_mesh = tetref.prepare(model["vertices"], model["tets"], dtype=torch.float32, device=dev)
        params = {k: model[k] for k in keys}
        for _, cam, _ in drawn["poses"]:
            rows = ref_chunk_rows(mesh.vertices, mesh.tets, cam, args.ref_pair_budget, args.ref_chunk_rows)
            out["chunk_rows"].append(rows)
            out["images"].append(tetref.render(ref_mesh, params, cam, chunk_rows=rows).cpu().numpy())
        out["ms"] = []
        for cam in timed[:args.ref_timed]:
            rows = ref_chunk_rows(mesh.vertices, mesh.tets, cam, args.ref_pair_budget, args.ref_chunk_rows)
            ms = synced_ms(lambda: tetref.render(ref_mesh, params, cam, chunk_rows=rows), torch)
            out["ms"].append(round(ms, 1))
        del ref_mesh, params
    out["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    torch.cuda.empty_cache()
    return out


def start2_row(tetcand, model, cull, drawn, timed, args, torch, counter, vertex: bool) -> tuple:
    """(record, images [(image, repeat max diff, dtype)]) of start2 on model with its vertex cull (vertex_cull_attr)
    set to cull for the load on the vertex layout, at its own CULL_TAU on the tet one: the cull's kept tets, whether
    the card's kernels for the layout were made, each pose rendered twice, the bands the card served, its median ms
    on the timed ring poses and its peak reserved memory."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rec = {"cull_tau": cull}
    with torch.no_grad():
        t = time.perf_counter()
        attr = vertex_cull_attr(tetcand) if vertex else "CULL_TAU"
        shipped = getattr(tetcand, attr)
        setattr(tetcand, attr, cull)
        try:
            state = tetcand.load(tetcand.prepare(model))
        finally:
            setattr(tetcand, attr, shipped)
        torch.cuda.synchronize()
        rec["load_seconds"] = round(time.perf_counter() - t, 3)
        fast = state.get("fast")
        rec["kept_tets"] = int(state["mesh"]["tets"].shape[0])
        rec["card_kernels"] = fast is not None and bool(fast.get("vertex")) == vertex
        tetcand.fast.fuse_bands = counter
        try:
            images = []
            for _, cam, _ in drawn["poses"]:
                a = tetcand.render(state, cam)
                b = tetcand.render(state, cam)
                torch.cuda.synchronize()
                images.append((a.cpu().numpy(), float((a.float() - b.float()).abs().max()),
                               str(a.dtype).replace("torch.", "")))
            rec["bands"] = counter.take()
            rec["start2_ms"] = [round(synced_ms(lambda: tetcand.render(state, cam), torch), 2)
                                for cam in timed[:args.timed]]
            counter.take()
        finally:
            tetcand.fast.fuse_bands = counter.original
        del state
    rec["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2 ** 20, 1)
    torch.cuda.empty_cache()
    return rec, images


def judge_row(rec: dict, images: list, ref: dict, drawn: dict) -> dict:
    """The row's per-pose metrics against tetref's frames, its worst per class, its timing and its problems."""
    import renderdiff
    rec["poses"] = []
    for (cls, cam, pairs), (img, rep, dtype), want, rows in zip(drawn["poses"], images, ref["images"],
                                                               ref["chunk_rows"]):
        m = renderdiff.compare_frame(img, want)
        m["dtype"] = dtype
        rec["poses"].append({"class": cls, "pairs": int(pairs), "size": [int(cam["width"]), int(cam["height"])],
                             "ref_chunk_rows": rows, "metrics": m, "repeat_max_abs": rep,
                             "failures": judge_frame(m, rep)})
    rec["worst"] = worst(rec["poses"])
    s_med = statistics.median(rec["start2_ms"]) if rec["start2_ms"] else None
    r_med = statistics.median(ref["ms"]) if ref["ms"] else None
    rec["timing"] = {"start2_median_ms": s_med, "tetref_median_ms": r_med,
                     "speedup": round(r_med / s_med, 2) if s_med and r_med else None}
    problems = [f"{p['class']} pose {i}: {r}" for i, p in enumerate(rec["poses"]) for r in p["failures"]]
    if not rec["card_kernels"]:
        problems.append("the card's kernels were not made for this layout")
    if rec["bands"]["errors"]:
        problems.append(f"the card's frame failed: {rec['bands']['errors'][0]}")
    if rec["bands"]["frames"] != 2 * len(drawn["poses"]) or rec["bands"]["served"] == 0:
        problems.append(f"the card ran {rec['bands']['frames']} frames and served {rec['bands']['served']} bands")
    rec["problems"] = problems
    rec["passed"] = not problems
    return rec


def child_scene(name, mesh_path, model_path, tetcand, args, torch) -> dict:
    import poses as poses_mod
    import tetloop
    import tetmesh
    import tetref
    from tetref import spec

    mesh = tetmesh.load(mesh_path)
    params, meta = tetloop.load_model(model_path)
    if spec.density_layout(params) != "vertex" or spec.color_kind(params) != "vertex":
        raise ValueError(f"{model_path}: not the vertex layout (density {spec.density_layout(params)!r}, "
                         f"colour {spec.color_kind(params)!r})")
    groups = {"vertex": {"vertex_log_density": params["vertex_log_density"], "vertex_sh": params["vertex_sh"]},
              "tet": tet_bake(mesh.tets, params["vertex_log_density"], params["vertex_sh"])}
    rng = np.random.default_rng(args.seed)
    drawn = poses_mod.draw(rng, mesh.vertices, mesh.tets, {"ring": args.ring, "near": args.near, "frame": args.frame})
    timed = [poses_mod.ring_pose(rng) for _ in range(max(args.timed, args.ref_timed))]
    dev = torch.device(DEVICE)
    base = {"vertices": torch.as_tensor(mesh.vertices, dtype=torch.float32, device=dev),
            "tets": torch.as_tensor(mesh.tets, dtype=torch.long, device=dev),
            "neighbors": torch.as_tensor(mesh.neighbors, dtype=torch.long, device=dev)}
    counter = BandCounter(tetcand.fast)
    out = {"mesh_sha256": mesh.meta.get("sha256"), "vertices": int(len(mesh.vertices)), "tets": int(len(mesh.tets)),
           "pose_cap": drawn["cap"], "redraws": drawn["redraws"], "reference": {}, "layouts": {}}
    for group, arrays in groups.items():
        model = dict(base, **{k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in arrays.items()},
                     seconds=60.0)
        # tetref's frames once per group: every cull row of the vertex layout is judged against the same ones.
        ref = ref_frames(tetref, model, list(arrays), drawn, timed, args, torch, mesh)
        out["reference"][group] = {"chunk_rows": ref["chunk_rows"], "ms": ref["ms"],
                                   "peak_allocated_mib": ref["peak_allocated_mib"]}
        culls = args.vertex_culls if group == "vertex" else (tetcand.CULL_TAU,)
        for cull in culls:
            row = f"vertex@{cull:g}" if group == "vertex" else "tet"
            rec, images = start2_row(tetcand, model, cull, drawn, timed, args, torch, counter, group == "vertex")
            rec = judge_row(rec, images, ref, drawn)
            out["layouts"][row] = rec
            print(f"{name} {row}: kept {rec['kept_tets']}/{out['tets']} tets, bands served {rec['bands']['served']} "
                  f"flagged {rec['bands']['flagged']}, worst {json.dumps(rec['worst'])}, start2 "
                  f"{rec['timing']['start2_median_ms']} ms, tetref {rec['timing']['tetref_median_ms']} ms, peak "
                  f"reserved {rec['peak_reserved_mib']} MiB (tetref {ref['peak_allocated_mib']} allocated), "
                  f"{'pass' if rec['passed'] else 'FAIL: ' + '; '.join(rec['problems'][:3])}", flush=True)
        del model, ref
    # The scene passes on the shipped cull (start2's own vertex threshold) and the per-tet bake; any other cull rows
    # are a sweep, reported and judged the same way.
    shipped = f"vertex@{getattr(tetcand, vertex_cull_attr(tetcand)):g}"
    out["passed_rows"] = sorted(r for r, rec in out["layouts"].items() if rec["passed"])
    out["passed"] = all(out["layouts"][r]["passed"] for r in (shipped, "tet") if r in out["layouts"]) and \
        shipped in out["layouts"]
    return out


def child(args) -> int:
    import torch
    import candidate
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    torch.cuda.set_per_process_memory_fraction(max(0.05, min(1.0, (args.cap_mib - CONTEXT_MIB) / total)))
    tetcand = candidate.load(args.build)
    import refcommon
    built = json.loads((Path(args.build) / "build.json").read_text()).get("candidate_sha256")
    report = {"build": str(args.build), "build_candidate_sha256": built,
              "start2_sha256": refcommon.tree_hash(CAMPAIGN / "reference" / "start2"),
              "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "seed": args.seed, "scenes": {}}
    for name, mesh_path, model_path in args.scene:
        report["scenes"][name] = child_scene(name, mesh_path, model_path, tetcand, args, torch)
    # The build must be of this checkout's start2, or the frames say nothing about it.
    report["build_is_start2"] = built == report["start2_sha256"]
    report["passed"] = report["build_is_start2"] and all(s["passed"] for s in report["scenes"].values())
    Path(args.child_out).write_text(json.dumps(report, indent=1, default=float))
    return 0


# --- the parent: the cap ------------------------------------------------------------------------------------------

def parent(args, argv, script=None, label: str = "card_start2") -> int:
    """Runs script (this file by default) as the child under the NVML cap; dump_start2.py reuses it."""
    import memcap
    uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    try:
        nvml = memcap.Nvml()
        card = nvml.card(uuid)
    except Exception as e:  # noqa: BLE001 - no cap, no run
        print(f"{label}: refused, no NVML cap on CUDA_VISIBLE_DEVICES={uuid!r}: {e}", file=sys.stderr)
        return 2
    others = memcap.foreign(nvml.processes(card), memcap.tree(os.getpid()))
    with tempfile.TemporaryDirectory() as tmp:
        child_out = Path(tmp) / "child.json"
        cmd = [sys.executable, "-I", str(Path(script or __file__).resolve()), *argv, "--child-out", str(child_out)]
        t = time.perf_counter()
        proc = subprocess.Popen(cmd, start_new_session=True)

        def kill():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        with memcap.Watch(lambda: nvml.processes(card), root_pid=proc.pid, limit_mib=args.cap_mib,
                          on_over=kill) as watch:
            code = proc.wait()
        mem = watch.result()
        report = json.loads(child_out.read_text()) if child_out.is_file() else {"passed": False, "scenes": {}}
    report["memcap"] = mem
    report["foreign_before"] = others
    report["child_exit"] = code
    report["wall_seconds"] = round(time.perf_counter() - t, 1)
    problems = []
    if report.get("build_is_start2") is False:
        problems.append("the build is not of this checkout's reference/start2")
    if mem["over_limit"]:
        problems.append(f"over the {args.cap_mib} MiB cap (peak {mem['peak_mib']})")
    if code != 0:
        problems.append(f"the child exited {code}")
    if others or mem["foreign"]:
        problems.append("card busy: a foreign compute process was on the card")
    report["problems"] = problems
    report["passed"] = bool(report.get("passed")) and not problems
    Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    print(f"{label}: {'PASS' if report['passed'] else 'FAIL'}; peak {mem['peak_mib']} MiB of cap {args.cap_mib}; "
          f"{report['wall_seconds']} s; {'; '.join(problems)}", flush=True)
    return 0 if report["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--scene", type=parse_scene, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap-mib", type=float, default=CAP_MIB)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ring", type=int, default=4)
    ap.add_argument("--near", type=int, default=4)
    ap.add_argument("--frame", type=int, default=2)
    ap.add_argument("--timed", type=int, default=12)
    ap.add_argument("--ref-timed", type=int, default=2)
    ap.add_argument("--ref-chunk-rows", type=int, default=64)
    ap.add_argument("--ref-pair-budget", type=int, default=REF_PAIR_BUDGET)
    ap.add_argument("--vertex-culls", type=parse_culls, default=VERTEX_CULLS)
    ap.add_argument("--child-out", type=Path, help=argparse.SUPPRESS)
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    if not 0 < args.cap_mib <= 8000:
        print("card_start2: --cap-mib must be in (0, 8000], the card's guard", file=sys.stderr)
        return 2
    if args.out.exists():
        print(f"card_start2: {args.out} exists", file=sys.stderr)
        return 2
    if args.child_out is not None:
        return child(args)
    return parent(args, argv)


if __name__ == "__main__":
    sys.exit(main())
