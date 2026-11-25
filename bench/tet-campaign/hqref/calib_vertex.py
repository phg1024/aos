"""Step 3 of the per-vertex density port (decision 21; Book, 2026-11-24): trainer.render_vertex on the card, against
vdensity's render and float64 autograd, and its training step's time and memory against the per-tet log-density step
(logd's), on a fitted lego mesh.

    <tet env>/bin/python -I calib_vertex.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out OUT.json
        --build-dir DIR [--views 8] [--grad-size 200] [--grad-views 2] [--iterations 60] [--device cuda]
        [--backend cuda|torch]

The per-vertex model is derived from the per-tet one (MODEL, a tet-colour snapshot such as logd-lego's 40k): each
vertex's log density is the mean of log sigma over the tets around it (clamped), the colours are the model's. Then:
1. forward: the first --views test cameras at the data's size; render_vertex against vdensity.render (float32, the
   score's render), both clamped: PSNR, max_abs, bad_share (calibrate.py's measures and bar: FORWARD_DB, BAD_SHARE);
   the per-tet model's trainer.render against tetref on the same cameras, as the control (logd's own agreement);
2. gradients: --grad-views test cameras at --grad-size, loss sum(image * w) with fixed random w; the truth is
   vdensity.render's float64 autograd; against it vdensity.render's float32 autograd (the control) and render_vertex
   in each trainer.PREFIX_MODES, for the vertex log densities and the SH: rel_l2 and bad_fraction (calibrate's); a
   mode passes at calibrate's strict bar or no worse than the float32 control (calibrate's control rule);
3. speed and memory: --iterations training steps after calibrate.WARMUP on the train views in order, with jitter
   and Adam (the fit's loss), for the per-tet model under log density (fit.Fit, density_param "log": logd's step)
   and for the per-vertex model (render_vertex; the vertex logs and SH as leaves, Adam at fit.py's rates): seconds
   per step, PyTorch's peaks, the mean hits per render, and for the per-vertex step the peak's excess over the
   per-tet step's per million hits, against the per-hit transients' estimate (PER_HIT_BYTES).
OUT.json after each step. Exit status: 0 every check passed, 1 a check failed or a step erred, 2 usage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import blender  # noqa: E402
import calibrate  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

FORMAT = "aos-ch13-hqref-calib-vertex-1"
# The band's per-hit transients in render_vertex beyond Composite's 12 kept bytes: two barycentric rows (2 x 16),
# tau and its gradient (8), the gathered colour and its gradient (24), the hit index and unit lengths (12), the
# corner indices (32, int64), the float64 end values and their gradients (32): an estimate, the measurement judges.
PER_HIT_BYTES = 140
LR = {"vertex": 0.05, "sh0": 0.01, "sh1": 0.0005}  # fit.py's rates (lr_density for the logs, as logd's)


def vertex_field(mesh: tetmesh.TetMesh, raw_density: np.ndarray) -> np.ndarray:
    """[V] float32: each vertex's mean of log sigma over its tets (sigma = softplus(raw), log clamped to the range)."""
    import vdensity
    raw = np.asarray(raw_density, np.float64)
    sigma = np.where(raw > 20.0, raw, np.log1p(np.exp(np.minimum(raw, 20.0))))
    logs = np.clip(np.log(np.maximum(sigma, 1e-300)), -vdensity.LOG_MAX, vdensity.LOG_MAX)
    V = len(mesh.vertices)
    acc, cnt = np.zeros(V), np.zeros(V)
    for j in range(4):
        np.add.at(acc, mesh.tets[:, j], logs)
        np.add.at(cnt, mesh.tets[:, j], 1.0)
    return (acc / np.maximum(cnt, 1.0)).astype(np.float32)


def forward(mesh, prepared, tet_params, v_params, test, views: int, backend: str) -> dict:
    import torch
    import tetref
    import trainer
    import vdensity
    out = {"vertex": [], "tet_control": []}
    with torch.no_grad():
        for i in range(min(views, len(test.names))):
            cam = tetloop.camera(test, i)
            a = trainer.render_vertex(prepared, v_params, cam, backend=backend).cpu().numpy()
            b = vdensity.render(prepared, v_params, cam).cpu().numpy()
            out["vertex"].append(calibrate.image_metrics(a, b))
            a = trainer.render(prepared, tet_params, cam, backend=backend).cpu().numpy()
            b = tetref.render(prepared, tet_params, cam).cpu().numpy()
            out["tet_control"].append(calibrate.image_metrics(a, b))
    for k in ("vertex", "tet_control"):
        rows = out[k]
        out[k] = {"views": rows, "psnr_min": min(r["psnr"] for r in rows), "bad_share_max": max(r["bad_share"] for r in rows)}
    v = out["vertex"]
    out["passed"] = bool(v["psnr_min"] >= calibrate.FORWARD_DB and v["bad_share_max"] <= calibrate.BAD_SHARE)
    return out


def gradients(mesh, vlog: np.ndarray, sh: np.ndarray, test, args, device: str) -> dict:
    import torch
    import tetref
    import trainer
    import vdensity
    out = {"cases": []}
    prep64 = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                            torch.as_tensor(mesh.tets, dtype=torch.long, device=device), dtype=torch.float64,
                            device=device)
    prep32 = tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                            torch.as_tensor(mesh.tets, dtype=torch.long, device=device), device=device)
    for g in range(min(args.grad_views, len(test.names))):
        cam = calibrate.scaled(tetloop.camera(test, g), args.grad_size)
        w = torch.as_tensor(np.random.default_rng(100 + g).normal(0, 1, (cam["height"], cam["width"], 3)),
                            device=device)

        def run(f, dtype):
            v = torch.tensor(vlog, dtype=dtype, device=device, requires_grad=True)
            s = torch.tensor(sh, dtype=dtype, device=device, requires_grad=True)
            (f({vdensity.KEY: v, "sh": s}) * w.to(dtype)).sum().backward()
            return v.grad.double().cpu().numpy(), s.grad.double().cpu().numpy()
        truth = run(lambda q: vdensity.render(prep64, q, cam), torch.float64)
        control = run(lambda q: vdensity.render(prep32, q, cam), torch.float32)
        case = {"view": g, "control": {"vertex": calibrate.grad_metrics(control[0], truth[0]),
                                       "sh": calibrate.grad_metrics(control[1], truth[1])}, "modes": {}}
        for mode in trainer.PREFIX_MODES:
            trainer.PREFIX = mode
            got = run(lambda q: trainer.render_vertex(prep32, q, cam, backend=args.backend), torch.float32)
            m = {"vertex": calibrate.grad_metrics(got[0], truth[0]), "sh": calibrate.grad_metrics(got[1], truth[1])}
            ok = all((m[k]["rel_l2"] <= calibrate.GRAD_REL_L2 and m[k]["bad_fraction"] <= calibrate.GRAD_BAD)
                     or (m[k]["rel_l2"] <= max(calibrate.GRAD_REL_L2, case["control"][k]["rel_l2"])
                         and m[k]["bad_fraction"] <= case["control"][k]["bad_fraction"]) for k in m)
            case["modes"][mode] = dict(m, passed=bool(ok))
        trainer.PREFIX = "float"
        out["cases"].append(case)
    out["passed"] = {mode: all(c["modes"][mode]["passed"] for c in out["cases"]) for mode in trainer.PREFIX_MODES}
    return out


def speed(mesh, prepared, model_arrays: dict, vlog: np.ndarray, train, args, device: str) -> dict:
    import torch
    import fit
    import trainer
    import vdensity
    images = torch.as_tensor(train.images, device=device).float() / 255.0
    cuda = str(device).startswith("cuda")
    gen = torch.Generator().manual_seed(1)
    out = {}

    def sync():
        if cuda:
            torch.cuda.synchronize()

    f = None
    for name in ("tet_log", "vertex"):
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        if name == "tet_log":
            f = fit.Fit(fit.merged({"renderer": args.backend, "density_param": "log", "jitter": True,
                                    "size": train.width}), mesh, device)
            f.load(model_arrays)
            step_render = f.render
            opt = f.optimizer
        else:
            sh = np.asarray(model_arrays["sh"], np.float32)
            v = torch.tensor(vlog, device=device, requires_grad=True)
            sh0 = torch.tensor(sh[:, :1], device=device, requires_grad=True)
            sh1 = torch.tensor(sh[:, 1:], device=device, requires_grad=True)
            opt = torch.optim.Adam([{"params": [v], "lr": LR["vertex"]}, {"params": [sh0], "lr": LR["sh0"]},
                                    {"params": [sh1], "lr": LR["sh1"]}], eps=1e-15)

            def step_render(cam):
                return trainer.render_vertex(prepared, {vdensity.KEY: v, "sh": torch.cat([sh0, sh1], 1)}, cam,
                                             backend=args.backend)
        hits, t0 = [], None
        for it in range(calibrate.WARMUP + args.iterations):
            if it == calibrate.WARMUP:
                sync()
                t0 = time.perf_counter()
            i = it % len(train.names)
            cam = tetloop.camera(train, i)
            cam["jitter"] = torch.rand((train.height, train.width, 2), generator=gen, dtype=torch.float64) - 0.5
            img = step_render(cam)
            hits.append(trainer.STATS["hits"])
            gt = images[i]
            loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1.0 - tetloop.ssim_torch(img, gt))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sync()
        out[name] = {"seconds_per_iteration": (time.perf_counter() - t0) / args.iterations,
                     "hits_mean": float(np.mean(hits)), "last_loss": float(loss.item()),
                     "torch_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2 ** 20 if cuda else None,
                     "torch_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2 ** 20 if cuda else None}
        del img, loss, opt, step_render
        f = None  # the per-tet Fit (its own prepared mesh and Adam) is freed before the per-vertex step's peak
    t, v = out["tet_log"], out["vertex"]
    out["vertex_over_tet"] = {"seconds": v["seconds_per_iteration"] / t["seconds_per_iteration"]}
    if cuda:
        extra = v["torch_peak_allocated_mib"] - t["torch_peak_allocated_mib"]
        band_hits = v["hits_mean"] * min(1.0, trainer.BAND_ROWS / train.height)
        out["vertex_over_tet"].update(
            peak_allocated_mib=extra, peak_reserved_mib=v["torch_peak_reserved_mib"] - t["torch_peak_reserved_mib"],
            hits_per_band=band_hits, estimate_mib=band_hits * PER_HIT_BYTES / 2 ** 20,
            bytes_per_band_hit=extra * 2 ** 20 / max(band_hits, 1.0))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--build-dir")
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--grad-size", type=int, default=200)
    ap.add_argument("--grad-views", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", choices=("cuda", "torch"), default="cuda")
    args = ap.parse_args(argv)
    if args.backend == "cuda" and not args.build_dir:
        print("calib_vertex: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    out = Path(args.out)
    report = {"format": FORMAT, "mesh": Path(args.mesh).name, "model": Path(args.model).name, "backend": args.backend}
    write = lambda: out.write_text(json.dumps(report, indent=1))  # noqa: E731
    try:
        import torch
        import tetref
        import trainer
        import vdensity
        if args.backend == "cuda":
            if not (Path(args.build_dir) / "build.json").exists():
                report["build"] = trainer.build(args.build_dir)
            trainer.load_extension(args.build_dir)
        arrays, meta = tetloop.load_model(Path(args.model))
        mesh = tetmesh.load(Path(args.mesh))
        if meta["mesh_sha256"] != mesh.meta["sha256"] or "sh" not in arrays:
            raise ValueError("the model must be a tet-colour snapshot of this mesh")
        size = int(meta["recipe"]["size"])
        test = blender.load_split(Path(args.scene_dir), "test", size, with_images=False)
        train = blender.load_split(Path(args.scene_dir), "train", size)
        vlog = vertex_field(mesh, arrays["density"])
        dev = args.device
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices, device=dev),
                                  torch.as_tensor(mesh.tets, dtype=torch.long, device=dev), device=dev)
        tet_params = {k: torch.as_tensor(np.asarray(v, np.float32), device=dev) for k, v in arrays.items()}
        v_params = {vdensity.KEY: torch.as_tensor(vlog, device=dev), "sh": tet_params["sh"]}
        report["tets"], report["vertices"] = int(len(mesh.tets)), int(len(mesh.vertices))
        report["forward"] = forward(mesh, prepared, tet_params, v_params, test, args.views, args.backend)
        write()
        report["gradients"] = gradients(mesh, vlog, np.asarray(arrays["sh"], np.float32), test, args, dev)
        write()
        report["speed"] = speed(mesh, prepared, arrays, vlog, train, args, dev)
        report["passed"] = bool(report["forward"]["passed"] and report["gradients"]["passed"][trainer.PREFIX])
        write()
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        report["error"] = f"{type(e).__name__}: {e}"
        write()
        print(f"calib_vertex: {report['error']}", file=sys.stderr)
        return 1
    print(json.dumps({"forward_psnr_min": round(report["forward"]["vertex"]["psnr_min"], 1),
                      "gradients": report["gradients"]["passed"], "speed": report["speed"]["vertex_over_tet"]}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
