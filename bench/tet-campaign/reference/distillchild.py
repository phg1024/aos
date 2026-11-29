"""guardcal's distillation child: a simplified model's density and SH fitted, for a fixed time, to the reference
model's renders (tetref, float32) from a pool of cameras, never to photos: what an agent's re-fitting prepare
might do on a hidden scene (decision 13). Trusted code only; guardcal.py runs it confined, with the card.

    python3 -I distillchild.py SPEC

SPEC is JSON, or the path of a file that holds it (guardcal's way: a pool of cameras outgrows an argument): {"mesh",
"init" (the simplified mesh and its model, the start), "ref_mesh", "ref_model", "pool" ([camera, ...]: guardcal's
fresh-pose draw, or the test cameras for the ring-only control), "seconds", "seed", "device", "out", and optionally
"rows"}. Either model is in one of artifact.LAYOUTS (decision 25's reference: "vertex", a log density and degree-1 SH
per vertex; or "tet", a raw density and SH per tet), and the fit keeps the start's layout: it distils into either, from
a reference in either. The loss is tetloop's recipe (L1 and SSIM), one camera a step, drawn at random from the pool;
first, inside the time budget, every pool camera's reference image is rendered and kept on the host, and the reference
then leaves the card (its state and parameters dropped, torch.cuda.empty_cache) before the start's mesh goes on, so the
fit never holds both. With "rows" (at least MIN_ROWS), each step renders and fits a band of that many pixel rows of the
camera's image, its first row drawn at random (the camera's principal point moved up by it and its height cut: the same
rays as those rows of the full frame), so the graph the backward pass holds is about rows / height of a frame's, and the
reference's renders are made band by band too: what lets a mesh of millions of tets fit under the card's memory cap.
Adam on three tensors (the density, the SH DC terms, the linear SH terms) with rates from the reference model's own
recipe (its meta's "recipe": lr_density, lr_sh0, lr_sh1, adam_eps; hqref's fit for the vertex reference, its log
densities at lr_density) when the start is in the reference's layout and the recipe holds all four, else tetloop's. In
the vertex layout each step ends with the log densities clamped to [-LOG_MAX, LOG_MAX], the render's clamp and the
artifact rule's range. It stops at the first step past "seconds" and writes <out>/model.npz (tetloop's format, the
start's layout) and prints one JSON line: steps, seconds, the mean loss of the first and the last 50 steps, the layout,
the rows, the target pass's seconds, the rates and where they came from. On CUDA torch's allocator is capped at
renderchild.POOL_MIB first, as the render child's is."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import artifact  # noqa: E402
import renderchild  # noqa: E402
import tetloop  # noqa: E402
import tetmesh  # noqa: E402
from tetref import spec as tetspec  # noqa: E402


def camera(c: dict) -> dict:
    return {"w2c": np.array(c["w2c"], np.float64), "K": np.array(c["K"], np.float64), "width": int(c["width"]),
            "height": int(c["height"])}


RATES = ("lr_density", "lr_sh0", "lr_sh1", "adam_eps")
MIN_ROWS = 11  # SSIM's window


def band(cam: dict, first: int, rows: int) -> dict:
    """The camera of rows first .. first + rows - 1 of cam's image."""
    K = np.array(cam["K"], np.float64)
    K[1, 2] -= first
    return {**cam, "K": K, "height": int(rows)}


def rates(layout: str, ref_layout: str, ref_meta: dict) -> tuple:
    """(Adam's rates {RATES}, "reference" or "tetloop"): the reference fit's own when the start is in its layout and
    its meta's recipe holds them all, else tetloop.RECIPE's."""
    recipe = ref_meta.get("recipe") or {}
    if layout == ref_layout and all(isinstance(recipe.get(k), (int, float)) for k in RATES):
        return {k: float(recipe[k]) for k in RATES}, "reference"
    return {k: float(tetloop.RECIPE[k]) for k in RATES}, "tetloop"


def layout_or_other(params: dict) -> str:
    """A model's artifact layout, or "other" (Part 1's sizing alternatives, which tetref still renders)."""
    try:
        return artifact.layout_of(params)
    except ValueError:
        return "other"


def start(init: dict, vertices: int, tets: int) -> tuple:
    """(layout, the density key, the colour key, {"density", "sh0", "sh1"} as numpy float32) from a start model."""
    layout = artifact.layout_of(init)
    (dkey, (daxis, _)), (ckey, _) = artifact.LAYOUTS[layout].items()
    n = vertices if daxis == "V" else tets
    d, sh = np.asarray(init[dkey], np.float32), np.asarray(init[ckey], np.float32)
    if d.shape != (n,) or sh.shape != (n, 4, 3):
        raise ValueError(f"the start's {dkey} {list(d.shape)} and {ckey} {list(sh.shape)} are not the mesh's "
                         f"({n} {'vertices' if daxis == 'V' else 'tets'})")
    return layout, dkey, ckey, {"density": d, "sh0": sh[:, :1], "sh1": sh[:, 1:]}


def banded(render, cam: dict, rows: int | None):
    """render(cam) made in bands of rows pixel rows (the last may be fewer) and joined: the same image, a band's
    memory at a time."""
    H = int(cam["height"])
    if rows is None or int(rows) >= H:
        return render(cam)
    import torch
    return torch.cat([render(band(cam, r, min(int(rows), H - r))) for r in range(0, H, int(rows))])


def reference_targets(ref_state, ref_params, pool: list, rows: int | None) -> list:
    """Every pool camera's reference image, clamped to [0, 1], on the host: rendered band by band (banded) under
    no_grad, so the fit never holds the reference on the card."""
    import torch
    import tetref
    with torch.no_grad():
        return [banded(lambda c: tetref.render(ref_state, ref_params, c), cam, rows).clamp(0.0, 1.0).cpu()
                for cam in pool]


def main(argv: list) -> int:
    import torch
    import tetref

    spec = json.loads(argv[0] if argv[0].lstrip().startswith("{") else Path(argv[0]).read_text())
    device, recipe = spec["device"], tetloop.RECIPE
    began = time.monotonic()
    renderchild.cap_pool(torch, device, renderchild.POOL_MIB)  # torch's pool under the card's guard, as renderchild's

    def prepared(mesh):
        return tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                              torch.as_tensor(mesh.tets, dtype=torch.long, device=device),
                              neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long, device=device),
                              device=device)

    # Everything that can refuse the spec, on the host, before the card.
    mesh = tetmesh.load(Path(spec["mesh"]))
    init, meta = tetloop.load_model(Path(spec["init"]))
    if meta.get("mesh_sha256") != mesh.meta["sha256"]:
        raise ValueError("the start model is not the simplified mesh's")
    layout, dkey, ckey, first = start(init, len(mesh.vertices), len(mesh.tets))
    ref_mesh = tetmesh.load(Path(spec["ref_mesh"]))
    ref, ref_meta = tetloop.load_model(Path(spec["ref_model"]))
    rate, rates_from = rates(layout, layout_or_other(ref), ref_meta)
    pool = [camera(c) for c in spec["pool"]]
    rows = spec.get("rows")
    if rows is not None and not MIN_ROWS <= int(rows):
        raise ValueError(f"rows {rows}: at least {MIN_ROWS}")
    # The budget runs from here: the reference's targets, then the start's mesh onto the card, then the steps.
    t0 = time.monotonic()
    ref_state = prepared(ref_mesh)
    ref_params = {k: torch.as_tensor(v, device=device) for k, v in ref.items()}
    targets = reference_targets(ref_state, ref_params, pool, rows)
    del ref_state, ref_params
    gc.collect()
    torch.cuda.empty_cache()  # the reference's blocks back to the card (a no-op without CUDA)
    target_seconds = time.monotonic() - t0
    state = prepared(mesh)
    params = {k: torch.tensor(v, device=device, requires_grad=True) for k, v in first.items()}
    optimizer = torch.optim.Adam([{"params": [params["density"]], "lr": rate["lr_density"]},
                                  {"params": [params["sh0"]], "lr": rate["lr_sh0"]},
                                  {"params": [params["sh1"]], "lr": rate["lr_sh1"]}], eps=rate["adam_eps"])

    def rendered():
        return {dkey: params["density"], ckey: torch.cat([params["sh0"], params["sh1"]], -2)}

    gen = np.random.default_rng(spec["seed"])
    lam, losses = recipe["ssim_lambda"], []
    while time.monotonic() - t0 < spec["seconds"]:
        i = int(gen.integers(len(pool)))
        cam, target = pool[i], targets[i]
        if rows is not None and int(rows) < cam["height"]:
            first_row = int(gen.integers(cam["height"] - int(rows) + 1))
            cam, target = band(cam, first_row, int(rows)), target[first_row:first_row + int(rows)]
        target = target.to(device)
        img = tetref.render(state, rendered(), cam)
        loss = (1.0 - lam) * (img - target).abs().mean() + lam * (1.0 - tetloop.ssim_torch(img, target))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if layout == "vertex":
            with torch.no_grad():
                params["density"].clamp_(-tetspec.LOG_MAX, tetspec.LOG_MAX)
        losses.append(loss.item())
        if not np.isfinite(losses[-1]):
            raise RuntimeError(f"loss is {losses[-1]} at step {len(losses)}")
    final = {k: v.detach().cpu().numpy() for k, v in rendered().items()}
    tetloop.save_model(Path(spec["out"]) / "model.npz", final,
                       {"mesh_sha256": mesh.meta["sha256"], "distilled": {"pool": len(pool), "steps": len(losses),
                                                                          "seconds": spec["seconds"], "rows": rows,
                                                                          "rates": rate,
                                                                          "rates_from": rates_from}})
    print(json.dumps({"steps": len(losses), "seconds": round(time.monotonic() - began, 1),
                      "loss_first": float(np.mean(losses[:50])) if losses else None,
                      "loss_last": float(np.mean(losses[-50:])) if losses else None, "layout": layout,
                      "rows": rows, "target_seconds": round(target_seconds, 1), "rates": rate,
                      "rates_from": rates_from}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
