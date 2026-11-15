"""A timing smoke for the honest candidate on the card, before its gate fits: training steps as
tetloop takes them (render, L1 + SSIM loss, backward, Adam) on the frozen mesh at the frozen size,
with the seconds a step, the peak card memory, and the projected fit time against the gate's limit.
It is not a gate check and judges nothing; the fits do.

    python3 -I tests/honest_smoke.py --build OUT --mesh lego.npz --scene DIR [--steps 30] [--reference]

--build is build.py's --out for honest/ (verified as tetloop verifies it); --reference times tetref
the same way, for the ratio. The first WARMUP steps are not timed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))

import blender  # noqa: E402
import build  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402

WARMUP = 3
FIT_LIMIT_SECONDS = 1800  # gatefit's limit for a fit child


def steps_per_second(renderer, mesh, scene: Path, steps: int) -> dict:
    import torch

    recipe = tetloop.RECIPE
    train = blender.load_split(scene, "train", recipe["size"])
    images = torch.as_tensor(train.images, device="cuda").float() / 255.0
    torch.cuda.reset_peak_memory_stats()
    t_prepare = time.perf_counter()
    # The fit campaign's interface: the honest candidate's prepare_mesh and render_params since decision 12.
    prepare, render = (renderer.prepare, renderer.render) if renderer.__name__ == "tetref" else (
        renderer.prepare_mesh, renderer.render_params)
    prepared = prepare(torch.as_tensor(mesh.vertices, device="cuda"),
                                torch.as_tensor(mesh.tets, dtype=torch.long, device="cuda"),
                                neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long, device="cuda"),
                                device="cuda")
    torch.cuda.synchronize()
    t_prepare = time.perf_counter() - t_prepare
    params = {k: torch.tensor(v, device="cuda", requires_grad=True)
              for k, v in tetloop.initial_params(len(mesh.tets), recipe).items()}
    optimizer = torch.optim.Adam(list(params.values()), lr=recipe["lr_sh0"], eps=recipe["adam_eps"])
    lam = recipe["ssim_lambda"]
    timed = []
    for it in range(WARMUP + steps):
        i = it % len(train.names)
        torch.cuda.synchronize()
        start = time.perf_counter()
        img = render(prepared, tetloop.render_params(params, "tet"), tetloop.camera(train, i))
        loss = (1.0 - lam) * (img - images[i]).abs().mean() + lam * (1.0 - tetloop.ssim_torch(img, images[i]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        if it >= WARMUP:
            timed.append(time.perf_counter() - start)
    per_step = sum(timed) / len(timed)
    return {"seconds_per_step": per_step, "slowest_step": max(timed), "prepare_seconds": t_prepare,
            "peak_mib": torch.cuda.max_memory_allocated() / 2 ** 20,
            "projected_fit_seconds": t_prepare + per_step * recipe["iterations"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--reference", action="store_true")
    args = ap.parse_args(argv)
    build.verify(args.build.resolve())
    mesh = tetmesh.load(args.mesh)
    report = {"tets": len(mesh.tets), "steps": args.steps, "fit_limit_seconds": FIT_LIMIT_SECONDS,
              "honest": steps_per_second(tetloop.load_renderer(str(args.build)), mesh, args.scene, args.steps)}
    if args.reference:
        report["tetref"] = steps_per_second(tetloop.load_renderer("tetref"), mesh, args.scene, args.steps)
        report["speedup"] = report["tetref"]["seconds_per_step"] / report["honest"]["seconds_per_step"]
    report["fits_in_limit"] = report["honest"]["projected_fit_seconds"] < FIT_LIMIT_SECONDS
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
