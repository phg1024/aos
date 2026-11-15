"""A diagnosis of the honest candidate's wrong images (preflight A, pa-r1: renderqual's worst views at 10-25 dB
on lego and ship, frame and ring). Run on the card in the tet env; it judges nothing.

    python3 -I tests/honest_diag.py --build BUILD --mesh MESH.npz --model MODEL.npz --out OUT.json
        [--seed N] [--pixels 12]

--build is build.py's --out for honest/. Per pose (renderqual's classes and counts, poses.draw, seeded):
honest's image (its prepare, load and render, under no_grad, as renderchild calls them) against tetref's in
float32; the PSNR; the bad pixels (any channel off by more than BAD); their share, bounding box and 16 x 16
tiles (how many tiles have any bad pixel, how many are mostly bad), and how many are background in one image
and not in the other (every channel above BACKGROUND_LEVEL).

Then for the two worst poses, up to --pixels bad pixels, each also seen through a 1 x 1 camera aimed along that
pixel's ray (the principal point moved by the pixel's column and row, so the ray is the same):
- the kernel's colour (1 x 1), tetref's in float32 and float64 (1 x 1);
- test_honest's numpy model of the kernel's walk (its double planes and float32 rays), twice: with the full
  frame's tile list for the pixel's tile (honest.tile_lists) and with the 1 x 1 frame's; its colour, step
  count and the tets it walks;
- a brute-force intersection in float64 of the ray with every tet (test_honest.brute_force): the tets it meets
  in order, and the first, which must be on the hull and in the tile's list;
- what the walk missed or added against the brute force (tets and length), and whether the first tet is listed.
So a wrong tile list, a wrong walk, a wrong composite and a kernel that differs from its own model each read
off differently. Nothing printed is a key or a path outside the given files.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reference"))
sys.path.insert(0, str(HERE))

import candidate  # noqa: E402
import poses  # noqa: E402
import tetmesh  # noqa: E402

BAD = 0.05
BACKGROUND_LEVEL = 0.98
TILE = 16
COUNTS = {"ring": 8, "near": 6, "frame": 6}


def psnr(a, b) -> float:
    mse = float(((np.clip(a, 0, 1) - np.clip(b, 0, 1)) ** 2).mean())
    return 300.0 if mse == 0 else min(-10 * math.log10(mse), 300.0)


def one_pixel(camera: dict, row: int, col: int) -> dict:
    K = np.array(camera["K"], np.float64)
    K[0, 2] -= col
    K[1, 2] -= row
    return {"w2c": np.array(camera["w2c"], np.float64), "K": K, "width": 1, "height": 1}


def as_np_camera(camera: dict) -> dict:
    return {"w2c": np.array(camera["w2c"], np.float64), "K": np.array(camera["K"], np.float64),
            "width": int(camera["width"]), "height": int(camera["height"])}


def pose_stats(a: np.ndarray, b: np.ndarray) -> dict:
    err = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(-1)
    bad = err > BAD
    H, W = bad.shape
    out = {"psnr": psnr(a, b), "bad_share": float(bad.mean()), "bad_pixels": int(bad.sum()),
           "max_err": float(err.max())}
    if bad.any():
        rows, cols = np.nonzero(bad)
        out["bbox"] = [int(rows.min()), int(rows.max()), int(cols.min()), int(cols.max())]
        th, tw = (H + TILE - 1) // TILE, (W + TILE - 1) // TILE
        share = np.zeros((th, tw))
        for r in range(th):
            for c in range(tw):
                block = bad[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
                share[r, c] = block.mean()
        out["tiles_any_bad"] = int((share > 0).sum())
        out["tiles_mostly_bad"] = int((share > 0.5).sum())
        out["tiles"] = int(th * tw)
        bg_a, bg_b = (a > BACKGROUND_LEVEL).all(-1), (b > BACKGROUND_LEVEL).all(-1)
        out["bad_background_honest_only"] = int((bad & bg_a & ~bg_b).sum())
        out["bad_background_reference_only"] = int((bad & bg_b & ~bg_a).sum())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pixels", type=int, default=12)
    args = ap.parse_args(argv)

    import torch
    import test_honest as model
    from tetref import vectorized

    mesh = tetmesh.load(Path(args.mesh))
    with np.load(args.model, allow_pickle=False) as z:
        density, sh = z["density"].astype(np.float32), z["sh"].astype(np.float32)
    dev = "cuda"
    honest = candidate.load(args.build)
    artifact = {"vertices": torch.as_tensor(mesh.vertices, dtype=torch.float32, device=dev),
                "tets": torch.as_tensor(mesh.tets, dtype=torch.long, device=dev),
                "neighbors": torch.as_tensor(mesh.neighbors, dtype=torch.long, device=dev),
                "density": torch.as_tensor(density, device=dev), "sh": torch.as_tensor(sh, device=dev)}
    state = honest.load(honest.prepare(artifact))
    refs = {}
    for name, dtype in (("f32", torch.float32), ("f64", torch.float64)):
        refs[name] = (vectorized.prepare(artifact["vertices"], artifact["tets"], dtype=dtype, device=dev),
                      {"density": torch.as_tensor(density, dtype=dtype, device=dev),
                       "sh": torch.as_tensor(sh, dtype=dtype, device=dev)})

    def draw_honest(cam):
        with torch.no_grad():
            img = honest.render(state, cam)
        torch.cuda.synchronize()
        return img.detach().cpu().numpy()

    def draw_ref(cam, which="f32"):
        prepared, params = refs[which]
        with torch.no_grad():
            return vectorized.render(prepared, params, cam).detach().cpu().numpy()

    drawn = poses.draw(np.random.default_rng(args.seed), mesh.vertices, mesh.tets, COUNTS)
    report = {"seed": args.seed, "bad_level": BAD, "poses": []}
    images = []
    for k, (cls, cam, pairs) in enumerate(drawn["poses"]):
        cam = as_np_camera(cam)
        a, b = draw_honest(cam), draw_ref(cam)
        row = {"pose": k, "class": cls, "size": [cam["width"], cam["height"]], "K": cam["K"].tolist(), **pose_stats(a, b)}
        report["poses"].append(row)
        images.append((cam, a, b))
        print(f"pose {k:2d} {cls:5s} {cam['width']}x{cam['height']} psnr {row['psnr']:6.1f} bad {row['bad_pixels']}",
              flush=True)

    # The honest mesh state's planes, as the kernel gets them (double), for the numpy model of its walk.
    normals = state["mesh"]["normals"].detach().cpu().numpy().astype(np.float64)
    offsets = state["mesh"]["offsets"].detach().cpu().numpy().astype(np.float64)
    normals64, offsets64 = model.planes(mesh.vertices, mesh.tets)
    sigma = np.log1p(np.exp(np.minimum(density.astype(np.float64), 30.0)))
    sigma = np.where(density > 30, density, sigma)
    worst = sorted(range(len(report["poses"])), key=lambda i: report["poses"][i]["psnr"])[:2]
    report["pixels"] = []
    for i in worst:
        cam, a, b = images[i]
        err = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(-1)
        rows, cols = np.nonzero(err > BAD)
        if not len(rows):
            continue
        pick = np.linspace(0, len(rows) - 1, min(args.pixels, len(rows))).astype(int)
        w2c, K = (torch.as_tensor(cam["w2c"], dtype=torch.float64, device=dev),
                  torch.as_tensor(cam["K"], dtype=torch.float64, device=dev))
        listed, start = honest.tile_lists(state["mesh"], w2c, K, cam["width"], cam["height"])
        listed, start = listed.cpu().numpy(), start.cpu().numpy()
        tiles_x = (cam["width"] + TILE - 1) // TILE
        origin = np.linalg.inv(cam["w2c"])[:3, 3]
        for j in pick:
            r, c = int(rows[j]), int(cols[j])
            one = one_pixel(cam, r, c)
            _, d64 = model.spec.rays(one)
            dk = d64.astype(np.float32).astype(np.float64)[0]  # the kernel's ray: float32, taken to double
            roomk = offsets - (normals * origin).sum(-1)
            tile = (r // TILE) * tiles_x + c // TILE
            full_list = listed[start[tile]:start[tile + 1]]
            one_list = model.tile_lists(mesh, one).get(0, [])
            rgb = model.tet_rgb(mesh, sh.astype(np.float64), one)
            brute = model.brute_force(normals64, offsets64 - (normals64 * origin).sum(-1), d64[0])
            room64 = offsets64 - (normals64 * origin).sum(-1)
            order = sorted(brute, key=lambda t: max(0.0, float(max(
                [room64[t, f] / (normals64[t, f] @ d64[0]) for f in range(4) if normals64[t, f] @ d64[0] < 0],
                default=0.0))))
            entry = {"pose": i, "class": report["poses"][i]["class"], "row": r, "col": c,
                     "honest": a[r, c].tolist(), "reference": b[r, c].tolist(),
                     "kernel_1x1": draw_honest(one)[0, 0].tolist(), "tetref_f32_1x1": draw_ref(one)[0, 0].tolist(),
                     "tetref_f64_1x1": draw_ref(one, "f64")[0, 0].tolist(),
                     "brute_tets": len(brute), "brute_length": float(sum(brute.values())),
                     "brute_first": int(order[0]) if order else None,
                     "first_listed_full": bool(order) and int(order[0]) in set(full_list.tolist()),
                     "first_listed_1x1": bool(order) and int(order[0]) in set(int(t) for t in one_list),
                     "full_list_len": int(len(full_list)), "list_1x1_len": len(one_list)}
            for name, lst in (("walk_full", full_list.tolist()), ("walk_1x1", [int(t) for t in one_list])):
                try:
                    steps = model.walk(mesh, normals, roomk, lst, dk, origin)
                    tets = [int(t) for t, _, _ in steps]
                    walked = {}
                    for t, _, length in steps:
                        walked[int(t)] = walked.get(int(t), 0.0) + float(length)
                    missed = sorted(set(brute) - set(walked))
                    extra = sorted(set(walked) - set(brute))
                    depth, color = 0.0, np.zeros(3)
                    for t, _, length in steps:
                        if length > 0:
                            tau = float(sigma[t] * length)
                            color += math.exp(-depth) * -math.expm1(-tau) * rgb[t]
                            depth += tau
                    color += math.exp(-depth)
                    entry[name] = {"steps": len(steps), "first": tets[0] if tets else None,
                                   "length": float(sum(walked.values())), "missed": len(missed),
                                   "missed_length": float(sum(brute[t] for t in missed)), "extra": len(extra),
                                   "color": color.tolist(),
                                   "first_missed": missed[:5]}
                except model.WalkFault as e:
                    entry[name] = {"fault": str(e)}
            report["pixels"].append(entry)
            print(json.dumps(entry)[:400], flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
