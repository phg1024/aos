"""Which hits give a per-vertex-colour fit's non-finite pixels, from fit.py's OUT/nonfinite.npz (Book, 2026-11-27,
ficus vcol-10k: 3 non-finite image values at iteration 881, stage 0, every param finite). CPU only, float32 as the
trainer's torch backend computes it (the CUDA kernels' arithmetic; a hit's entry and length can differ from the
card's in the last bit, so a 0 / 0 on the card need not recur here: the sums' distribution says how near it is).

    <tet env>/bin/python -I vcol_nonfinite.py --dump OUT/nonfinite.npz [--colour-term const] [--rows 20]
        [--backward] [--out REPORT.json]

Per band of --rows image rows: the dumped view's hits (trainer.torch_hits, in VertexComposite's order), their plane
barycentrics at entry and exit (trainer._vertex_band), and the hits' colours (trainer._effective_colour) under two
colour weights: "plain", lam / sum(lam) (trainer.unit_sum before vdensity.colour_weights), and "guarded",
vdensity.colour_weights; each way's band image (trainer._vertex_forward, torch). Reported: per way the hits with a
non-finite colour and the non-finite pixels (row, column); over all hits the barycentric sums' distribution (exactly
0; |sum - 1| over 0.01, LAM_SLACK and 0.5; a value outside [-LAM_SLACK, 1 + LAM_SLACK]) and how many rows the guard
changes; the LIST hits with the smallest |sum| at either end and every hit with a non-finite plain colour, each with
its pixel, tet, barycentrics, sums, end logs, tau, its tet's smallest float32 height (and over the mesh's median),
and its largest |colour| both ways; the two images' largest difference on pixels finite in both, and how many
pixels differ at all; the vertices with a non-finite dumped density gradient, projected into the view (pixel box
and median). --colour-term defaults to OUT/fit.json's recipe. With --backward: trainer.render_vertex (torch, the
guarded weights) of the view and the backward of the image's sum: the gradients' non-finite counts. Prints one JSON
line (and writes it to --out). Exit status: 0 written, 1 failed, 2 usage.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "reference"))

FORMAT = "aos-ch13-hqref-vcol-nonfinite-1"
LIST = 20


def plain_weights(lam):
    """trainer.unit_sum before vdensity.colour_weights."""
    return lam / lam.sum(1, keepdim=True)


@contextlib.contextmanager
def weights(fn):
    import trainer
    old = trainer.unit_sum
    trainer.unit_sum = fn
    try:
        yield
    finally:
        trainer.unit_sum = old


def load(dump: Path, colour_term: str | None):
    import torch
    import tetref
    import vdensity
    z = np.load(dump)
    if colour_term is None:
        colour_term = json.loads((dump.parent / "fit.json").read_text())["recipe"]["colour_term"]
    mesh = tetref.prepare(torch.as_tensor(z["vertices"]), torch.as_tensor(z["tets"], dtype=torch.long))
    vlog = torch.as_tensor(z["param_density"], dtype=torch.float32)
    sh = torch.cat([torch.as_tensor(z["param_sh0"]), torch.as_tensor(z["param_sh1"])], -2).float()
    if vlog.shape != (len(z["vertices"]),) or sh.shape != (len(z["vertices"]), 4, 3):
        raise ValueError(f"not a per-vertex density and colour dump: density {tuple(vlog.shape)}, sh {tuple(sh.shape)}")
    cam = {"w2c": z["w2c"], "K": z["K"], "width": int(z["width"]), "height": int(z["height"])}
    if "jitter" in z.files:
        cam["jitter"] = torch.as_tensor(z["jitter"])
    return z, mesh, {vdensity.KEY: vlog, "vertex_sh": sh}, cam, float(z["background"]), colour_term


def rays(mesh, cam):
    import torch
    import trainer
    from tetref import vectorized as tv
    W, H = cam["width"], cam["height"]
    if cam.get("jitter") is None:
        origin, dirs, w2c, K = tv.camera_rays(cam, torch.float32, None)
        return origin, dirs, tv.screen_boxes(mesh, w2c, K, W, H), w2c, K
    origin, dirs, w2c, K = trainer.jittered_rays(cam, cam["jitter"], torch.float32, None)
    return origin, dirs, trainer.widened(tv.screen_boxes(mesh, w2c, K, W, H), W, H), w2c, K


def project(vertices, w2c, K) -> np.ndarray:
    """[N, 2] (column, row) pixel coordinates of world points, as tetref.screen_boxes projects."""
    v = np.asarray(vertices, np.float64)
    w2c, K = np.asarray(w2c, np.float64), np.asarray(K, np.float64)
    c = v @ w2c[:3, :3].T + w2c[:3, 3]
    return np.stack([c[:, 0] / c[:, 2] * K[0, 0] + K[0, 2], c[:, 1] / c[:, 2] * K[1, 1] + K[1, 2]], 1)


def analyse(dump: Path, colour_term: str | None = None, rows: int = 20, backward: bool = False) -> dict:
    import torch
    import trainer
    import vdensity
    from tetref import vectorized as tv
    z, mesh, params, cam, background, colour_term = load(dump, colour_term)
    W, H = cam["width"], cam["height"]
    origin, dirs, boxes, w2c, K = rays(mesh, cam)
    rgb = tv.corner_colors(mesh, params, "vertex", origin).contiguous()
    vlog = params[vdensity.KEY]
    normals, offsets, heights = mesh["normals"], mesh["offsets"], mesh["heights"]
    hmin = heights.abs().min(1).values
    hmed = float(hmin.median())
    S = vdensity.LAM_SLACK
    counts = {"hits": 0, "sum_zero": 0, "sum_off_0.01": 0, f"sum_off_{S}": 0, "sum_off_0.5": 0,
              "value_outside_slack": 0, "rows_guarded": 0}
    ways = {"plain": plain_weights, "guarded": vdensity.colour_weights}
    out = {w: {"nonfinite_colour_hits": 0, "nonfinite_pixels": []} for w in ways}
    smallest, bad_rows, diff_max, differ = [], [], 0.0, 0
    sum_min = float("inf")

    def detail(i, pix, tet, t_in, length, lam_in, lam_out, a, b, X, cols, row0):
        p = int(pix[i]) + row0 * W
        t = int(tet[i])
        return {"pixel": [p // W, p % W], "tet": t, "t_in": float(t_in[i]), "length": float(length[i]),
                "lam_in": lam_in[i].tolist(), "lam_out": lam_out[i].tolist(),
                "sum_in": float(lam_in[i].sum()), "sum_out": float(lam_out[i].sum()),
                "l_in": float(a[i]), "l_out": float(b[i]), "tau": float(X[i]),
                "height_min": float(hmin[t]), "height_rel": float(hmin[t]) / hmed,
                "colour_absmax": {w: float(c[i].abs().max()) for w, c in cols.items()}}

    with torch.no_grad():
        for row0 in range(0, H, rows):
            row1 = min(row0 + rows, H)
            n_pixels = (row1 - row0) * W
            pix, tet, t_in, length = trainer.torch_hits(mesh, origin, dirs, *boxes, row0, row1, W)
            o = trainer.order_key(pix, t_in) if len(pix) else pix
            pix, tet, t_in, length = pix[o], tet[o], t_in[o], length[o]
            starts = trainer.starts_of(pix, n_pixels)
            lam_in, lam_out, _, a, b, _ = trainer._vertex_band(normals, offsets, heights, mesh["tets"], vlog, origin,
                                                               dirs, pix + row0 * W, tet, t_in, length)
            s = torch.stack([lam_in.sum(1), lam_out.sum(1)], 1)  # [M, 2]
            lam = torch.stack([lam_in, lam_out], 1)  # [M, 2, 4]
            counts["hits"] += len(pix)
            counts["sum_zero"] += int((s == 0).any(1).sum())
            for k, lim in (("sum_off_0.01", 0.01), (f"sum_off_{S}", S), ("sum_off_0.5", 0.5)):
                counts[k] += int(((s - 1).abs() > lim).any(1).sum())
            counts["value_outside_slack"] += int(((lam < -S) | (lam > 1 + S)).flatten(1).any(1).sum())
            cols, imgs, X = {}, {}, None
            for w, fn in ways.items():
                with weights(fn):
                    X, c = trainer._effective_colour(rgb, tet, lam_in, lam_out, length, a, b, colour_term)
                cols[w] = c
                imgs[w] = trainer._vertex_forward("torch", mesh, origin, dirs, row0, W, starts, t_in,
                                                  X.to(rgb.dtype), c.contiguous(), background)
                out[w]["nonfinite_colour_hits"] += int((~torch.isfinite(c).all(1)).sum())
                bad_pix = torch.nonzero(~torch.isfinite(imgs[w]).all(1))[:, 0] + row0 * W
                out[w]["nonfinite_pixels"] += [[int(q) // W, int(q) % W] for q in bad_pix]
            g_rows = ((vdensity.colour_weights(lam_in) != plain_weights(lam_in)).any(1)
                      | (vdensity.colour_weights(lam_out) != plain_weights(lam_out)).any(1))
            counts["rows_guarded"] += int(g_rows.sum())
            both = torch.isfinite(imgs["plain"]).all(1) & torch.isfinite(imgs["guarded"]).all(1)
            if both.any():
                d = (imgs["plain"][both] - imgs["guarded"][both]).abs()
                diff_max = max(diff_max, float(d.max()))
                differ += int((d > 0).any(1).sum())
            if len(pix):
                m = s.abs().min(1).values
                sum_min = min(sum_min, float(m.min()))
                for i in torch.topk(m, min(LIST, len(m)), largest=False).indices.tolist():
                    smallest.append(detail(i, pix, tet, t_in, length, lam_in, lam_out, a, b, X, cols, row0))
                for i in torch.nonzero(~torch.isfinite(cols["plain"]).all(1))[:, 0][:LIST].tolist():
                    bad_rows.append(detail(i, pix, tet, t_in, length, lam_in, lam_out, a, b, X, cols, row0))
    smallest.sort(key=lambda r: min(abs(r["sum_in"]), abs(r["sum_out"])))
    report = {"format": FORMAT, "dump": str(dump), "iteration": int(z["iteration"]), "view": int(z["view"]),
              "colour_term": colour_term, "tets": int(len(z["tets"])), "height_min_median": hmed,
              "jitter": "jitter" in z.files, "counts": counts, "abs_sum_min": sum_min, "ways": out,
              "image_diff_max_on_finite": diff_max, "pixels_differing": differ,
              "smallest_sums": smallest[:LIST], "nonfinite_plain_hits": bad_rows[:LIST]}
    if "grad_density" in z.files:
        bad_v = np.nonzero(~np.isfinite(z["grad_density"]))[0]
        uv = project(z["vertices"][bad_v], w2c.numpy(), K.numpy()) if len(bad_v) else np.zeros((0, 2))
        report["nonfinite_grad_vertices"] = {
            "vertices": int(len(bad_v)),
            "pixel_box": None if not len(bad_v) else [float(uv[:, 1].min()), float(uv[:, 1].max()),
                                                     float(uv[:, 0].min()), float(uv[:, 0].max())],
            "pixel_median": None if not len(bad_v) else [float(np.median(uv[:, 1])), float(np.median(uv[:, 0]))]}
    if backward:
        p = {k: v.clone().requires_grad_(True) for k, v in params.items()}
        img = trainer.render_vertex(mesh, p, cam, background, backend="torch", colour_term=colour_term)
        img.sum().backward()
        report["backward_guarded"] = {"image_nonfinite": int((~torch.isfinite(img)).sum()),
                                      **{k: {"nonfinite": int((~torch.isfinite(v.grad)).sum()),
                                             "size": int(v.grad.numel())} for k, v in p.items()}}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--colour-term")
    ap.add_argument("--rows", type=int, default=20)
    ap.add_argument("--backward", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.rows < 1:
        print("vcol_nonfinite: --rows is at least 1", file=sys.stderr)
        return 2
    try:
        report = analyse(Path(args.dump), args.colour_term, args.rows, args.backward)
    except Exception as e:  # noqa: BLE001 - reported, then the run fails
        print(f"vcol_nonfinite: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    text = json.dumps(report)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
