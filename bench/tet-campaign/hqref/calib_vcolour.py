"""Per-vertex colour over the vertex field on the card (decision 23; Book, 2026-11-26): trainer.render_vertex with
vertex_sh against vdensity's render (its exact colour term, pure torch) and float64 autograd, the constant-colour
check against the per-tet path, and its training step's time and memory against vden's (per-vertex density, per-tet
colour), on a fitted vden mesh. calib_vertex.py's measures and bars.

    <tet env>/bin/python -I calib_vcolour.py --scene-dir DIR --mesh MESH.npz --model MODEL.npz --out OUT.json
        --build-dir DIR [--views 8] [--grad-size 200] [--grad-views 2] [--iterations 60] [--device cuda]
        [--backend cuda|torch] [--colour-terms exact,const]

MODEL is a vden snapshot (vdensity.KEY and per-tet "sh", such as refine-js-logd-vden's 40k). Its per-vertex colour
model keeps the field and gives each vertex the mean of the SH of the tets around it. Every per-vertex-colour check
runs once for each of --colour-terms (vdensity.COLOUR_TERMS; the cheap ones after Book's ruling on the ball screen,
2026-11-26), with the truth and the scoring render under the same term; the report keeps each under its term:
forward["terms"][term], gradients["passed"][term], speed["terms"][term]. Then:
1. forward: the first --views test cameras at the data's size, both clamped:
   - "vertex_colour": render_vertex against vdensity.render (float32), PSNR, max_abs and bad_share against
     calibrate's FORWARD_DB and BAD_SHARE;
   - "tet_control": the vden model the same way (vden's own agreement);
   - each render timed (trainer_ms, vdensity_ms; the medians skip the first view's warmup), and per term
     vdensity_ms_ratio, score.py's render of per-vertex colour over vden's: the arm's scoring factor (and
     trainer_ms_ratio, the training renderer's forward over vden's);
   - "constant": Book's check, trainer.VertexComposite fed each tet's colour at its four corners against the same
     call fed the per-tet colours, which must agree to rounding (max_abs at most CONSTANT_ABS);
2. gradients: --grad-views test cameras at --grad-size, loss sum(image * w) with fixed random w; the truth is
   vdensity.render's float64 autograd; against it the float32 autograd (the control) and render_vertex in each
   trainer.PREFIX_MODES, for the vertex logs and vertex_sh (calibrate's bar or the control's, as calib_vertex);
   and the same for vden itself, the model's per-tet colour ("vden", "vden_passed"), so that a miss can be told
   apart as lever 1's or the fitted model's (Book, 2026-11-26);
3. speed and memory: --iterations training steps after calibrate.WARMUP on the train views in order, with jitter,
   the fit's loss and Adam at fit.py's rates, for vden (render_vertex, per-tet colour) and for per-vertex colour:
   seconds per step, PyTorch's peaks, the mean hits per render, and the per-vertex-colour step's excess.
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

FORMAT = "aos-ch13-hqref-calib-vcolour-2"  # 2: each per-vertex-colour check under its colour term
LR = {"vertex": 0.05, "sh0": 0.01, "sh1": 0.0005}  # fit.py's rates
CONSTANT_ABS = 1e-5  # float32: c (lam_in + ...) sums of barycentrics that are 1 to rounding


def vertex_colours(mesh: tetmesh.TetMesh, sh: np.ndarray) -> np.ndarray:
    """[V, 4, 3] float32: each vertex's mean SH over the tets around it."""
    V = len(mesh.vertices)
    sh = np.asarray(sh, np.float64)
    acc, cnt = np.zeros((V, 4, 3)), np.zeros(V)
    for j in range(4):
        np.add.at(acc, mesh.tets[:, j], sh)
        np.add.at(cnt, mesh.tets[:, j], 1.0)
    return (acc / np.maximum(cnt, 1.0)[:, None, None]).astype(np.float32)


def constant_check(prepared, vlog, sh, cam, backend: str, colour_term: str = "exact") -> dict:
    """VertexComposite on the same rays with each tet's colour at its four corners (under colour_term) against the
    per-tet colours: any term's effective colour is c then."""
    import torch
    import trainer
    from tetref import vectorized as tv
    W, H = int(cam["width"]), int(cam["height"])
    origin, dirs, w2c, K = tv.camera_rays(cam, sh.dtype, sh.device)
    rgb = tv.colors(prepared, sh, origin).contiguous()
    args = (prepared["normals"].contiguous(), prepared["offsets"].contiguous(), prepared["heights"].contiguous(),
            prepared["tets"], origin.contiguous(), dirs.contiguous(), tv.screen_boxes(prepared, w2c, K, W, H), W, H,
            1.0, backend)
    with torch.no_grad():
        a = trainer.VertexComposite.apply(vlog, rgb, *args)
        b = trainer.VertexComposite.apply(vlog, rgb[:, None, :].expand(-1, 4, -1).contiguous(), *args, colour_term)
    m = calibrate.image_metrics(b.cpu().numpy(), a.cpu().numpy())
    m["max_abs"] = float((a - b).abs().max())
    return m


def timed(f, cuda: bool):
    """(f(), milliseconds), synchronised on the card."""
    import torch
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = f()
    if cuda:
        torch.cuda.synchronize()
    return r, 1e3 * (time.perf_counter() - t0)


def forward(prepared, tet_params, vc_params, test, views: int, backend: str, terms=("exact",)) -> dict:
    import torch
    import trainer
    import vdensity
    cuda = prepared["tets"].is_cuda
    rows = {"tet_control": [], **{t: [] for t in terms}}
    constant = {t: [] for t in terms}

    def summary(r):
        return {"views": r, "psnr_min": min(x["psnr"] for x in r), "bad_share_max": max(x["bad_share"] for x in r),
                "trainer_ms_median": float(np.median([x["trainer_ms"] for x in r[1:] or r])),
                "vdensity_ms_median": float(np.median([x["vdensity_ms"] for x in r[1:] or r]))}

    with torch.no_grad():
        for i in range(min(views, len(test.names))):
            cam = tetloop.camera(test, i)
            for key, params, term in [("tet_control", tet_params, "exact")] + [(t, vc_params, t) for t in terms]:
                a, ms_a = timed(lambda: trainer.render_vertex(prepared, params, cam, backend=backend,
                                                              colour_term=term), cuda)
                b, ms_b = timed(lambda: vdensity.render(prepared, params, cam, colour_term=term), cuda)
                row = calibrate.image_metrics(a.clamp(0, 1).cpu().numpy(), b.clamp(0, 1).cpu().numpy())
                rows[key].append(dict(row, trainer_ms=ms_a, vdensity_ms=ms_b))
            if i < 2:
                for t in terms:
                    constant[t].append(constant_check(prepared, tet_params[vdensity.KEY], tet_params["sh"], cam,
                                                      backend, t))
    out = {"tet_control": summary(rows["tet_control"]), "terms": {}}
    tc = out["tet_control"]
    for t in terms:
        v = summary(rows[t])
        c = {"views": constant[t], "max_abs": max(r["max_abs"] for r in constant[t])}
        # the score's render (vdensity.render, score.py's) of per-vertex colour against vden's: the arm's scoring factor
        out["terms"][t] = {"vertex_colour": v, "constant": c,
                           "vdensity_ms_ratio": v["vdensity_ms_median"] / tc["vdensity_ms_median"],
                           "trainer_ms_ratio": v["trainer_ms_median"] / tc["trainer_ms_median"],
                           "passed": bool(v["psnr_min"] >= calibrate.FORWARD_DB
                                          and v["bad_share_max"] <= calibrate.BAD_SHARE
                                          and c["max_abs"] <= CONSTANT_ABS)}
    out["passed"] = all(out["terms"][t]["passed"] for t in terms)
    return out


def gradients(mesh, vlog: np.ndarray, vsh: np.ndarray, test, args, device: str, sh: np.ndarray | None = None,
              terms=("exact",)) -> dict:
    import torch
    import tetref
    import trainer
    import vdensity
    out = {"cases": []}
    verts = torch.as_tensor(mesh.vertices, device=device)
    tets = torch.as_tensor(mesh.tets, dtype=torch.long, device=device)
    prep64 = tetref.prepare(verts, tets, dtype=torch.float64, device=device)
    prep32 = tetref.prepare(verts, tets, device=device)
    for g in range(min(args.grad_views, len(test.names))):
        cam = calibrate.scaled(tetloop.camera(test, g), args.grad_size)
        w = torch.as_tensor(np.random.default_rng(100 + g).normal(0, 1, (cam["height"], cam["width"], 3)),
                            device=device)

        def run(f, dtype, colour, key):
            v = torch.tensor(vlog, dtype=dtype, device=device, requires_grad=True)
            s = torch.tensor(colour, dtype=dtype, device=device, requires_grad=True)
            (f({vdensity.KEY: v, key: s}) * w.to(dtype)).sum().backward()
            return v.grad.double().cpu().numpy(), s.grad.double().cpu().numpy()

        def judge(colour, key, term="exact"):
            truth = run(lambda q: vdensity.render(prep64, q, cam, colour_term=term), torch.float64, colour, key)
            control = run(lambda q: vdensity.render(prep32, q, cam, colour_term=term), torch.float32, colour, key)
            case = {"control": {"vertex": calibrate.grad_metrics(control[0], truth[0]),
                                key: calibrate.grad_metrics(control[1], truth[1])}, "modes": {}}
            for mode in trainer.PREFIX_MODES:
                trainer.PREFIX = mode
                got = run(lambda q: trainer.render_vertex(prep32, q, cam, backend=args.backend, colour_term=term),
                          torch.float32, colour, key)
                m = {"vertex": calibrate.grad_metrics(got[0], truth[0]), key: calibrate.grad_metrics(got[1], truth[1])}
                ok = all((m[k]["rel_l2"] <= calibrate.GRAD_REL_L2 and m[k]["bad_fraction"] <= calibrate.GRAD_BAD)
                         or (m[k]["rel_l2"] <= max(calibrate.GRAD_REL_L2, case["control"][k]["rel_l2"])
                             and m[k]["bad_fraction"] <= case["control"][k]["bad_fraction"]) for k in m)
                case["modes"][mode] = dict(m, passed=bool(ok))
            trainer.PREFIX = "float"
            return case
        case = {"view": g, "terms": {t: judge(vsh, "vertex_sh", t) for t in terms}}
        if sh is not None:  # vden itself (per-tet colour) on the same model: is a miss lever 1's or the model's?
            case["vden"] = judge(sh, "sh")
        out["cases"].append(case)
    out["passed"] = {t: {mode: all(c["terms"][t]["modes"][mode]["passed"] for c in out["cases"])
                         for mode in trainer.PREFIX_MODES} for t in terms}
    if sh is not None:
        out["vden_passed"] = {mode: all(c["vden"]["modes"][mode]["passed"] for c in out["cases"])
                              for mode in trainer.PREFIX_MODES}
    return out


def speed(prepared, vlog: np.ndarray, sh: np.ndarray, vsh: np.ndarray, train, args, device: str,
          terms=("exact",)) -> dict:
    import torch
    import trainer
    import vdensity
    images = torch.as_tensor(train.images, device=device).float() / 255.0
    cuda = str(device).startswith("cuda")
    gen = torch.Generator().manual_seed(1)
    out = {}

    def sync():
        if cuda:
            torch.cuda.synchronize()

    for name, colour, key, term in [("vden", sh, "sh", "exact")] + [(t, vsh, "vertex_sh", t) for t in terms]:
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        v = torch.tensor(vlog, device=device, requires_grad=True)
        sh0 = torch.tensor(colour[:, :1], device=device, requires_grad=True)
        sh1 = torch.tensor(colour[:, 1:], device=device, requires_grad=True)
        opt = torch.optim.Adam([{"params": [v], "lr": LR["vertex"]}, {"params": [sh0], "lr": LR["sh0"]},
                                {"params": [sh1], "lr": LR["sh1"]}], eps=1e-15)
        hits, t0 = [], None
        for it in range(calibrate.WARMUP + args.iterations):
            if it == calibrate.WARMUP:
                sync()
                t0 = time.perf_counter()
            i = it % len(train.names)
            cam = tetloop.camera(train, i)
            cam["jitter"] = torch.rand((train.height, train.width, 2), generator=gen, dtype=torch.float64) - 0.5
            img = trainer.render_vertex(prepared, {vdensity.KEY: v, key: torch.cat([sh0, sh1], 1)}, cam,
                                        backend=args.backend, colour_term=term)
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
        del img, loss, opt, v, sh0, sh1
    a = out["vden"]
    result = {"vden": a, "terms": {}}
    for t in terms:
        b = out[t]
        over = {"seconds": b["seconds_per_iteration"] / a["seconds_per_iteration"]}
        if cuda:
            extra = b["torch_peak_allocated_mib"] - a["torch_peak_allocated_mib"]
            band_hits = b["hits_mean"] * min(1.0, trainer.BAND_ROWS / train.height)
            over.update(peak_allocated_mib=extra,
                        peak_reserved_mib=b["torch_peak_reserved_mib"] - a["torch_peak_reserved_mib"],
                        hits_per_band=band_hits, bytes_per_band_hit=extra * 2 ** 20 / max(band_hits, 1.0))
        result["terms"][t] = dict(b, vertex_colour_over_vden=over)
    return result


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
    ap.add_argument("--colour-terms", default="exact,const",
                    help="comma-separated vdensity.COLOUR_TERMS for per-vertex colour (default exact,const)")
    args = ap.parse_args(argv)
    import vdensity
    terms = tuple(t for t in args.colour_terms.split(",") if t)
    if not terms or len(set(terms)) != len(terms) or any(t not in vdensity.COLOUR_TERMS for t in terms):
        print("calib_vcolour: --colour-terms takes distinct terms of exact, const, mid", file=sys.stderr)
        return 2
    if args.backend == "cuda" and not args.build_dir:
        print("calib_vcolour: --backend cuda takes --build-dir", file=sys.stderr)
        return 2
    out = Path(args.out)
    report = {"format": FORMAT, "mesh": Path(args.mesh).name, "model": Path(args.model).name, "backend": args.backend,
              "colour_terms": list(terms)}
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
        if meta["mesh_sha256"] != mesh.meta["sha256"] or vdensity.layout(arrays) != "vertex" or "sh" not in arrays:
            raise ValueError("the model must be a vden snapshot (per-vertex density, per-tet colour) of this mesh")
        size = int(meta["recipe"]["size"])
        test = blender.load_split(Path(args.scene_dir), "test", size, with_images=False)
        train = blender.load_split(Path(args.scene_dir), "train", size)
        vlog = np.asarray(arrays[vdensity.KEY], np.float32)
        sh = np.asarray(arrays["sh"], np.float32)
        vsh = vertex_colours(mesh, sh)
        dev = args.device
        prepared = tetref.prepare(torch.as_tensor(mesh.vertices, device=dev),
                                  torch.as_tensor(mesh.tets, dtype=torch.long, device=dev), device=dev)
        v = torch.as_tensor(vlog, device=dev)
        tet_params = {vdensity.KEY: v, "sh": torch.as_tensor(sh, device=dev)}
        vc_params = {vdensity.KEY: v, "vertex_sh": torch.as_tensor(vsh, device=dev)}
        report["tets"], report["vertices"] = int(len(mesh.tets)), int(len(mesh.vertices))
        report["forward"] = forward(prepared, tet_params, vc_params, test, args.views, args.backend, terms)
        write()
        report["gradients"] = gradients(mesh, vlog, vsh, test, args, dev, sh, terms)
        write()
        report["speed"] = speed(prepared, vlog, sh, vsh, train, args, dev, terms)
        report["passed"] = bool(report["forward"]["passed"]
                                and all(report["gradients"]["passed"][t][trainer.PREFIX] for t in terms))
        write()
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        report["error"] = f"{type(e).__name__}: {e}"
        write()
        print(f"calib_vcolour: {report['error']}", file=sys.stderr)
        return 1
    f, sp = report["forward"]["terms"], report["speed"]["terms"]
    print(json.dumps({"terms": {t: {"forward_psnr_min": round(f[t]["vertex_colour"]["psnr_min"], 1),
                                    "constant_max_abs": f[t]["constant"]["max_abs"],
                                    "vdensity_ms_ratio": round(f[t]["vdensity_ms_ratio"], 2),
                                    "gradients": report["gradients"]["passed"][t],
                                    "speed": sp[t]["vertex_colour_over_vden"]} for t in terms},
                      "vden_gradients": report["gradients"].get("vden_passed")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
