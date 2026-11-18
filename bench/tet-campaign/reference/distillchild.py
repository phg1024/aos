"""guardcal's distillation child: a simplified model's density and SH fitted, for a fixed time, to the reference
model's renders (tetref, float32) from a pool of cameras, never to photos: what an agent's re-fitting prepare
might do on a hidden scene (decision 13). Trusted code only; guardcal.py runs it confined, with the card.

    python3 -I distillchild.py SPEC

SPEC is JSON: {"mesh", "init" (the simplified mesh and its model, the start), "ref_mesh", "ref_model",
"pool" ([camera, ...]: guardcal's fresh-pose draw, or the test cameras for the ring-only control), "seconds",
"seed", "device", "out"}. The loss and the optimizer are tetloop's recipe (L1 and SSIM, Adam with its three
rates), one camera a step, drawn at random from the pool; the reference's render of a camera is made once and
kept. It stops at the first step past "seconds" and writes <out>/model.npz (tetloop's format) and prints one
JSON line: steps, seconds, the mean loss of the first and the last 50 steps.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tetloop  # noqa: E402
import tetmesh  # noqa: E402


def camera(c: dict) -> dict:
    return {"w2c": np.array(c["w2c"], np.float64), "K": np.array(c["K"], np.float64), "width": int(c["width"]),
            "height": int(c["height"])}


def main(argv: list) -> int:
    import torch
    import tetref

    spec = json.loads(argv[0])
    device, recipe = spec["device"], tetloop.RECIPE
    began = time.monotonic()

    def prepared(path):
        mesh = tetmesh.load(Path(path))
        return mesh, tetref.prepare(torch.as_tensor(mesh.vertices, device=device),
                                    torch.as_tensor(mesh.tets, dtype=torch.long, device=device),
                                    neighbors=torch.as_tensor(mesh.neighbors, dtype=torch.long, device=device),
                                    device=device)

    mesh, state = prepared(spec["mesh"])
    _, ref_state = prepared(spec["ref_mesh"])
    ref, _ = tetloop.load_model(Path(spec["ref_model"]))
    ref_params = {k: torch.as_tensor(v, device=device) for k, v in ref.items()}
    init, meta = tetloop.load_model(Path(spec["init"]))
    if meta.get("mesh_sha256") != mesh.meta["sha256"]:
        raise ValueError("the start model is not the simplified mesh's")
    params = {"density": torch.tensor(init["density"], device=device, requires_grad=True),
              "sh0": torch.tensor(init["sh"][:, :1], device=device, requires_grad=True),
              "sh1": torch.tensor(init["sh"][:, 1:], device=device, requires_grad=True)}
    optimizer = torch.optim.Adam([{"params": [params["density"]], "lr": recipe["lr_density"]},
                                  {"params": [params["sh0"]], "lr": recipe["lr_sh0"]},
                                  {"params": [params["sh1"]], "lr": recipe["lr_sh1"]}], eps=recipe["adam_eps"])
    pool = [camera(c) for c in spec["pool"]]
    targets = {}
    gen = np.random.default_rng(spec["seed"])
    lam, losses = recipe["ssim_lambda"], []
    t0 = time.monotonic()
    while time.monotonic() - t0 < spec["seconds"]:
        i = int(gen.integers(len(pool)))
        if i not in targets:
            with torch.no_grad():
                targets[i] = tetref.render(ref_state, ref_params, pool[i]).clamp(0.0, 1.0)
        img = tetref.render(state, tetloop.render_params(params, "tet"), pool[i])
        loss = (1.0 - lam) * (img - targets[i]).abs().mean() + lam * (1.0 - tetloop.ssim_torch(img, targets[i]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if not np.isfinite(losses[-1]):
            raise RuntimeError(f"loss is {losses[-1]} at step {len(losses)}")
    final = {k: v.detach().cpu().numpy() for k, v in tetloop.render_params(params, "tet").items()}
    tetloop.save_model(Path(spec["out"]) / "model.npz", final,
                       {"mesh_sha256": mesh.meta["sha256"], "distilled": {"pool": len(pool), "steps": len(losses),
                                                                          "seconds": spec["seconds"]}})
    print(json.dumps({"steps": len(losses), "seconds": round(time.monotonic() - began, 1),
                      "loss_first": float(np.mean(losses[:50])) if losses else None,
                      "loss_last": float(np.mean(losses[-50:])) if losses else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
