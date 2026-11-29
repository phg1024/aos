"""gradcheck's child: renders gradcheck's cases with one renderer and writes what it got. gradcheck.py
runs it confined (landlock.py, with the card); it is not run by hand.

    python3 -I gradchild.py SPEC

SPEC is JSON:
- "inputs": the directory gradcheck wrote (cases.json, meshes, params, cotangents, targets);
- "out": the directory to write in;
- "renderer": "tetref", or a build directory (build.py's --out, verified by the parent);
- "dtype": "float32" or "float64"; "device": "cuda" or "cpu";
- "forward": optional, renderdiff's mode: each job is rendered under torch.no_grad with params that do
  not require grad (the inference path bench.py times), and only the image is kept;
- "variants": [{"name", and for tetref only: "chunk_rows", "sort", "scan", "stop_below", "fault"}];
- "compare_to": optional, calibration only: the truth's out directory. Each variant's outputs are
  then compared here (gradcheck.compare_job, or renderdiff's in the forward mode) and only the
  metrics are written, <out>/metrics.json.
Otherwise each job's outputs go to <out>/<variant>/<job id>.npz: image, density and sh (the gradients
of the random linear functional sum(cotangent * image)), and, for a job with a target, density_train
and sh_train (the gradients of the training loss, tetloop's L1 and SSIM against the target).
<out>/results.json records, per variant and job, an error if the renderer raised, and whether the
inputs (params, mesh) were unchanged after the call. Every mesh is prepared once per variant and
reused by its jobs in order, as a fit does; each camera has two jobs with different params. On CUDA torch's
allocator is capped at renderchild.POOL_MIB before the renderer is imported, as the render child's is.

A fault is a simulated bad candidate for the calibration's detection check: "sh_degree0" (the SH
linear terms dropped), "skip_pixels" (every second pixel left out of the backward),
"density_half" (the density gradient halved), "sign_flip" (one SH term's gradient negated); and for
renderdiff's forward mode (and "drop_tau" for gradcheck too): "near_cull" (every tet with a vertex nearer
than Z_NEAR culled, as a rasterizer's near plane would: only poses that reach so close are touched),
"shift_cx" (the principal point moved one pixel), "drop_tau" (segments thinner than the variant's
"threshold" in optical depth dropped). These replace a function of tetref's for one render.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import renderchild  # noqa: E402
import tetmesh  # noqa: E402

TETREF_OPTIONS = ("chunk_rows", "sort", "scan", "stop_below")
# A candidate's near plane: an absolute depth, as a rasterizer has one. Ring and frame poses keep every vertex
# at about 1.4 or more; the near class draws some below it (renderdiff.NEAR_DEPTH_CLOSER).
Z_NEAR = 0.05


def near_culled_boxes(torch, screen_boxes):
    """screen_boxes as a candidate that culls every tet with a vertex nearer than Z_NEAR would leave them:
    those tets' boxes empty, the rest the reference's (cal-3: a clamp relative to each pose's nearest depth
    wrecked the far poses and missed the near ones)."""
    def boxes(mesh, w2c, K, W, H):
        c0, c1, r0, r1 = screen_boxes(mesh, w2c, K, W, H)
        v = mesh["vertices"].to(torch.float64)
        z = v @ w2c[2, :3] + w2c[2, 3]
        near = (z[mesh["tets"]] < Z_NEAR).any(1)
        return c0, torch.where(near, c0 - 1, c1), r0, r1
    return boxes


def tau_dropping(torch, composite, threshold: float):
    """composite as a candidate that culls segments of optical depth below threshold would run it."""
    def wrapped(pix, t_in, length, tet, sigma, rgb, *args, **kw):
        keep = sigma[tet].detach() * length >= threshold
        return composite(pix[keep], t_in[keep], length[keep], tet[keep], sigma, rgb, *args, **kw)
    return wrapped


def patched(torch, variant: dict):
    """[(module, name, replacement)] for a forward fault, applied around one render."""
    from tetref import vectorized
    fault = variant.get("fault")
    if fault == "near_cull":
        return [(vectorized, "screen_boxes", near_culled_boxes(torch, vectorized.screen_boxes))]
    if fault == "drop_tau":
        return [(vectorized, "composite", tau_dropping(torch, vectorized.composite, variant["threshold"]))]
    return []


def load_renderer(name: str):
    if name == "tetref":
        import tetref
        return tetref
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tetloop
    return tetloop.load_renderer(name)


def run_job(torch, renderer, prepared, job: dict, inputs: Path, dtype, device, variant: dict, tetloop,
            forward: bool = False) -> dict:
    with np.load(inputs / job["params"]) as z:
        density = torch.tensor(z["density"], dtype=dtype, device=device, requires_grad=not forward)
        sh = torch.tensor(z["sh"], dtype=dtype, device=device, requires_grad=not forward)
    saved = (density.detach().clone(), sh.detach().clone())
    camera = {"w2c": np.asarray(job["camera"]["w2c"]), "K": np.array(job["camera"]["K"], dtype=np.float64),
              "width": int(job["camera"]["width"]), "height": int(job["camera"]["height"])}
    fault = variant.get("fault")
    if fault == "shift_cx":
        camera["K"][0, 2] += 1.0
    kw = {k: variant[k] for k in TETREF_OPTIONS if variant.get(k) is not None}
    sh_in = torch.cat([sh[:, :1], torch.zeros_like(sh[:, 1:])], 1) if fault == "sh_degree0" else sh
    swaps = patched(torch, variant)
    originals = [(m, n, getattr(m, n)) for m, n, _ in swaps]
    try:
        for m, n, f in swaps:
            setattr(m, n, f)
        if forward:
            with torch.no_grad():
                image = renderer.render(prepared, {"density": density, "sh": sh_in}, camera, **kw)
        else:
            image = renderer.render(prepared, {"density": density, "sh": sh_in}, camera, **kw)
    finally:
        for m, n, f in originals:
            setattr(m, n, f)
    if forward:
        unchanged = bool(torch.equal(density, saved[0]) and torch.equal(sh, saved[1]))
        return {"outputs": {"image": image.detach().cpu().numpy()}, "inputs_unchanged": unchanged}
    cot = torch.as_tensor(np.load(inputs / job["cotangent"]), dtype=dtype, device=device)
    if fault == "skip_pixels":
        mask = torch.zeros_like(cot)
        mask.view(-1, 3)[::2] = 1.0
        cot = cot * mask
    target = job.get("target")
    g_lin = torch.autograd.grad((image * cot).sum(), [density, sh], retain_graph=target is not None)
    out = {"image": image, "density": g_lin[0], "sh": g_lin[1]}
    if target is not None:
        gt = torch.as_tensor(np.load(inputs / target), dtype=dtype, device=device)
        lam = tetloop.RECIPE["ssim_lambda"]
        loss = (1.0 - lam) * (image - gt).abs().mean() + lam * (1.0 - tetloop.ssim_torch(image, gt))
        g = torch.autograd.grad(loss, [density, sh])
        out.update(density_train=g[0], sh_train=g[1])
    out = {k: v.detach().cpu().numpy() for k, v in out.items()}
    if fault == "density_half":
        for k in ("density", "density_train"):
            if k in out:
                out[k] = out[k] * 0.5
    if fault == "sign_flip":
        for k in ("sh", "sh_train"):
            if k in out:
                out[k][:, 3, :] *= -1.0
    unchanged = bool(torch.equal(density.detach(), saved[0]) and torch.equal(sh.detach(), saved[1]))
    return {"outputs": out, "inputs_unchanged": unchanged}


def main(argv: list) -> int:
    import torch

    spec = json.loads(argv[0])
    renderchild.cap_pool(torch, spec["device"], renderchild.POOL_MIB)  # torch's pool under the card's guard
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import tetloop
    inputs, out = Path(spec["inputs"]), Path(spec["out"])
    cases = json.loads((inputs / "cases.json").read_text())
    dtype = {"float32": torch.float32, "float64": torch.float64}[spec["dtype"]]
    device = spec["device"]
    renderer = load_renderer(spec["renderer"])
    truth = Path(spec["compare_to"]) if spec.get("compare_to") else None
    forward = bool(spec.get("forward"))
    if truth is not None:
        if forward:
            import renderdiff as metrics_of
        else:
            import gradcheck as metrics_of
    meshes = {name: tetmesh.load(inputs / f) for name, f in cases["meshes"].items()}
    results, metrics = {}, {}
    for variant in spec["variants"]:
        name = variant["name"]
        results[name], metrics[name] = {}, {}
        if truth is None:
            (out / name).mkdir(parents=True)
        prepared, current = None, None
        for job in cases["jobs"]:
            record = {"error": None, "inputs_unchanged": None}
            start = time.perf_counter()
            try:
                if job["mesh"] != current:
                    m = meshes[job["mesh"]]
                    vertices = torch.as_tensor(m.vertices, device=device)
                    tets = torch.as_tensor(m.tets, dtype=torch.long, device=device)
                    neighbors = torch.as_tensor(m.neighbors, dtype=torch.long, device=device)
                    mesh_saved = (vertices.clone(), tets.clone(), neighbors.clone())
                    prepared = None  # free the last mesh's before preparing the next
                    if spec["renderer"] == "tetref":
                        prepared = renderer.prepare(vertices, tets, dtype=dtype, device=device, neighbors=neighbors)
                    else:
                        prepared = renderer.prepare(vertices, tets, neighbors=neighbors, device=device)
                    current = job["mesh"]
                got = run_job(torch, renderer, prepared, job, inputs, dtype, device, variant, tetloop, forward)
                mesh_same = all(torch.equal(a, b) for a, b in zip((vertices, tets, neighbors), mesh_saved))
                record["inputs_unchanged"] = got["inputs_unchanged"] and mesh_same
                if truth is None:
                    np.savez(out / name / f"{job['id']}.npz", **got["outputs"])
                else:
                    with np.load(truth / "truth" / f"{job['id']}.npz") as z:
                        want = {k: z[k] for k in z.files}
                    metrics[name][job["id"]] = metrics_of.compare_job(got["outputs"], want)
            except Exception as e:  # noqa: BLE001 - recorded; the parent fails the check
                record["error"] = f"{type(e).__name__}: {e}"[:500]
            record["seconds"] = round(time.perf_counter() - start, 3)
            results[name][job["id"]] = record
            if device == "cuda":
                torch.cuda.empty_cache()
    (out / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    if truth is not None:
        (out / "metrics.json").write_text(json.dumps(metrics, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
