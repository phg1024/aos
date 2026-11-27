"""Which hits give a per-vertex-colour fit's non-finite pixels, from fit.py's OUT/nonfinite.npz (Book, 2026-11-27,
ficus vcol-10k: 3 non-finite image values at iteration 881, stage 0, every param finite). The dumped view through
the trainer's own render (trainer.render_vertex) on the CPU (its torch backend) or, with --device cuda, on the card
(the fit's CUDA path: find_hits and the composite kernels, the mesh, rays and per-hit math on the card as fit.py
computes them), each time under two colour weights: "plain", lam / sum(lam) (trainer.unit_sum before
vdensity.colour_weights), and "guarded", vdensity.colour_weights.

    <tet env>/bin/python -I vcol_nonfinite.py --dump OUT/nonfinite.npz [--device cpu|cuda --build-dir DIR]
        [--colour-term const] [--tet T ...] [--backward] [--out REPORT.json]

The hits are read where the render computes them (trainer._vertex_band and trainer._effective_colour, wrapped
while the forward runs). Reported: per way the hits with a non-finite colour, the non-finite pixels (row, column)
and with --backward the backward of the image's sum (non-finite image values and gradients); over all hits the
barycentric sums' distribution (exactly 0; |sum - 1| over 0.01, LAM_SLACK and 0.5; a value outside [-LAM_SLACK,
1 + LAM_SLACK]) and the rows the guard changes ("rows_guarded"); the LIST hits with the smallest |sum| at either end
and every hit with a non-finite plain colour, each with its pixel, tet, barycentrics, sums, end logs, tau, its
tet's smallest float32 height (and over the mesh's median) and its largest |colour| both ways; the two images'
largest difference on pixels finite in both, and how many pixels differ; the vertices with a non-finite dumped
density gradient projected into the view (pixel box and median). Each --tet: every hit on it as the render computed
it, and as the CPU computes it (tetref's plane test over the tet's box, float32), for the card against the CPU.
--colour-term defaults to OUT/fit.json's recipe; --build-dir is the fit's (trainer.load_extension checks its
sources). Prints one JSON line (and writes it to --out). Exit status: 0 written, 1 failed, 2 usage.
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

FORMAT = "aos-ch13-hqref-vcol-nonfinite-2"
LIST = 20


def plain_weights(lam):
    """trainer.unit_sum before vdensity.colour_weights."""
    return lam / lam.sum(1, keepdim=True)


@contextlib.contextmanager
def patched(module, name, value):
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def load(dump: Path, colour_term: str | None, device: str):
    """(npz, mesh, params, camera, background, colour term) on device, as fit.py prepares them."""
    import torch
    import tetref
    import vdensity
    z = np.load(dump)
    if colour_term is None:
        colour_term = json.loads((dump.parent / "fit.json").read_text())["recipe"]["colour_term"]
    mesh = tetref.prepare(torch.as_tensor(z["vertices"], device=device),
                          torch.as_tensor(z["tets"], dtype=torch.long, device=device), device=device)
    vlog = torch.as_tensor(z["param_density"], dtype=torch.float32, device=device)
    sh = torch.cat([torch.as_tensor(z["param_sh0"]), torch.as_tensor(z["param_sh1"])], -2).float().to(device)
    if vlog.shape != (len(z["vertices"]),) or sh.shape != (len(z["vertices"]), 4, 3):
        raise ValueError(f"not a per-vertex density and colour dump: density {tuple(vlog.shape)}, sh {tuple(sh.shape)}")
    cam = {"w2c": z["w2c"], "K": z["K"], "width": int(z["width"]), "height": int(z["height"])}
    if "jitter" in z.files:
        cam["jitter"] = torch.as_tensor(z["jitter"])
    return z, mesh, {vdensity.KEY: vlog, "vertex_sh": sh}, cam, float(z["background"]), colour_term


def rays(mesh, cam, device):
    """(origin, dirs, screen boxes, w2c, K) as trainer.render_vertex computes them."""
    import torch
    import trainer
    from tetref import vectorized as tv
    W, H = cam["width"], cam["height"]
    if cam.get("jitter") is None:
        origin, dirs, w2c, K = tv.camera_rays(cam, torch.float32, device)
        return origin, dirs, tv.screen_boxes(mesh, w2c, K, W, H), w2c, K
    origin, dirs, w2c, K = trainer.jittered_rays(cam, cam["jitter"], torch.float32, device)
    return origin, dirs, trainer.widened(tv.screen_boxes(mesh, w2c, K, W, H), W, H), w2c, K


def project(vertices, w2c, K) -> np.ndarray:
    """[N, 2] (column, row) pixel coordinates of world points, as tetref.screen_boxes projects."""
    v = np.asarray(vertices, np.float64)
    w2c, K = np.asarray(w2c, np.float64), np.asarray(K, np.float64)
    c = v @ w2c[:3, :3].T + w2c[:3, 3]
    return np.stack([c[:, 0] / c[:, 2] * K[0, 0] + K[0, 2], c[:, 1] / c[:, 2] * K[1, 1] + K[1, 2]], 1)


def hit_row(W, p, t, t_in, length, lam_in, lam_out) -> dict:
    return {"pixel": [p // W, p % W], "tet": t, "t_in": float(t_in), "length": float(length),
            "lam_in": lam_in.tolist(), "lam_out": lam_out.tolist(), "sum_in": float(lam_in.sum()),
            "sum_out": float(lam_out.sum())}


class Recorder:
    """Wraps trainer._vertex_band and trainer._effective_colour while a forward runs: the hits' statistics (on the
    first way only: the barycentrics do not depend on the weights) and each way's colours."""

    def __init__(self, W: int, hmin, hmed: float, watched):
        import vdensity
        S = vdensity.LAM_SLACK
        self.W, self.hmin, self.hmed, self.watched = W, hmin, hmed, list(watched)
        self.counts = {"hits": 0, "sum_zero": 0, "sum_off_0.01": 0, f"sum_off_{S}": 0, "sum_off_0.5": 0,
                       "value_outside_slack": 0, "rows_guarded": 0}
        self.sum_min = float("inf")
        self.smallest, self.bad = [], {}
        self.watch_rows = {t: [] for t in self.watched}
        self.nonfinite_colour = {}
        self.way, self.stats, self.active, self.band = None, True, False, None

    def vertex_band(self, real):
        def wrapped(normals, offsets, heights, tets, vlog, origin, dirs, pix_global, tet, t_in, length):
            out = real(normals, offsets, heights, tets, vlog, origin, dirs, pix_global, tet, t_in, length)
            if self.active:
                self.band = (pix_global, tet, t_in, length)
                if self.stats:
                    self.note(pix_global, tet, t_in, length, out[0], out[1], out[3], out[4], out[5])
            return out
        return wrapped

    def effective_colour(self, real):
        def wrapped(corner_rgb, tet, lam_in, lam_out, length, a, b, colour_term="exact"):
            X, c = real(corner_rgb, tet, lam_in, lam_out, length, a, b, colour_term)
            if self.active:
                import torch
                bad = ~torch.isfinite(c).all(1)
                self.nonfinite_colour[self.way] = self.nonfinite_colour.get(self.way, 0) + int(bad.sum())
                pix = self.band[0]
                for i in torch.nonzero(bad)[:, 0][:LIST].tolist():
                    key = (int(pix[i]), int(tet[i]))
                    row = self.bad.setdefault(key, self.detail(int(pix[i]), int(tet[i]), self.band[2][i], length[i],
                                                               lam_in[i], lam_out[i], a[i], b[i], X[i]))
                    row.setdefault("colour_absmax", {})[self.way] = float(c[i].abs().max())
            return X, c
        return wrapped

    def detail(self, p, t, t_in, length, lam_in, lam_out, a, b, X) -> dict:
        r = hit_row(self.W, p, t, t_in, length, lam_in, lam_out)
        r.update(l_in=float(a), l_out=float(b), tau=float(X), height_min=float(self.hmin[t]),
                 height_rel=float(self.hmin[t]) / self.hmed)
        return r

    def note(self, pix, tet, t_in, length, lam_in, lam_out, a, b, tau):
        import torch
        import vdensity
        S = vdensity.LAM_SLACK
        if not len(pix):
            return
        s = torch.stack([lam_in.sum(1), lam_out.sum(1)], 1)
        lam = torch.stack([lam_in, lam_out], 1)
        c = self.counts
        c["hits"] += len(pix)
        c["sum_zero"] += int((s == 0).any(1).sum())
        for k, lim in (("sum_off_0.01", 0.01), (f"sum_off_{S}", S), ("sum_off_0.5", 0.5)):
            c[k] += int(((s - 1).abs() > lim).any(1).sum())
        c["value_outside_slack"] += int(((lam < -S) | (lam > 1 + S)).flatten(1).any(1).sum())
        c["rows_guarded"] += int(((vdensity.colour_weights(lam_in) != plain_weights(lam_in)).any(1)
                                  | (vdensity.colour_weights(lam_out) != plain_weights(lam_out)).any(1)).sum())
        m = s.abs().min(1).values
        self.sum_min = min(self.sum_min, float(m.min()))
        for i in torch.topk(m, min(LIST, len(m)), largest=False).indices.tolist():
            self.smallest.append(self.detail(int(pix[i]), int(tet[i]), t_in[i], length[i], lam_in[i], lam_out[i],
                                             a[i], b[i], tau[i]))
        for t in self.watched:
            for i in torch.nonzero(tet == t)[:, 0].tolist():
                self.watch_rows[t].append(hit_row(self.W, int(pix[i]), t, t_in[i], length[i], lam_in[i], lam_out[i]))

    @contextlib.contextmanager
    def on(self, way: str, stats: bool):
        import trainer
        self.way, self.stats, self.active = way, stats, True
        try:
            with patched(trainer, "_vertex_band", self.vertex_band(trainer._vertex_band)), \
                    patched(trainer, "_effective_colour", self.effective_colour(trainer._effective_colour)):
                yield
        finally:
            self.active = False


def cpu_tet_hits(z, cam, tets, colour_term) -> dict:
    """Every hit on each tet as the CPU computes it: tetref's plane test (float32) over the tet's screen box, then
    trainer._vertex_band."""
    import torch
    import trainer
    from tetref import vectorized as tv
    _, mesh, params, cam, _, _ = load_cached(z, cam, colour_term)
    origin, dirs, boxes, _, _ = rays(mesh, cam, None)
    W = cam["width"]
    out = {}
    for t in tets:
        c0, c1, r0, r1 = (int(x[t]) for x in boxes)
        if c0 > c1 or r0 > r1:
            out[t] = []
            continue
        rr, cc = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
        pix = torch.as_tensor((rr * W + cc).ravel(), dtype=torch.long)
        tet = torch.full_like(pix, t)
        t_in, length, hit = tv.segments(mesh, origin, dirs, pix, tet)
        pix, tet, t_in, length = pix[hit], tet[hit], t_in[hit], length[hit]
        lam_in, lam_out, *_ = trainer._vertex_band(mesh["normals"], mesh["offsets"], mesh["heights"], mesh["tets"],
                                                   params["vertex_log_density"], origin, dirs, pix, tet, t_in, length)
        out[t] = [hit_row(W, int(pix[i]), t, t_in[i], length[i], lam_in[i], lam_out[i]) for i in range(len(pix))]
    return out


def load_cached(z, cam, colour_term):
    """load()'s CPU arrays from an npz already open."""
    import torch
    import tetref
    import vdensity
    mesh = tetref.prepare(torch.as_tensor(z["vertices"]), torch.as_tensor(z["tets"], dtype=torch.long))
    sh = torch.cat([torch.as_tensor(z["param_sh0"]), torch.as_tensor(z["param_sh1"])], -2).float()
    params = {vdensity.KEY: torch.as_tensor(z["param_density"], dtype=torch.float32), "vertex_sh": sh}
    return z, mesh, params, dict(cam), float(z["background"]), colour_term


def analyse(dump: Path, colour_term: str | None = None, backward: bool = False, device: str = "cpu",
            build_dir: Path | None = None, tets=()) -> dict:
    import torch
    import trainer
    import vdensity
    if device == "cuda":
        if build_dir is None:
            raise ValueError("--device cuda needs the fit's --build-dir")
        trainer.load_extension(build_dir)
    elif device != "cpu":
        raise ValueError(f"device is cpu or cuda, not {device!r}")
    z, mesh, params, cam, background, colour_term = load(dump, colour_term, device)
    W, H = cam["width"], cam["height"]
    backend = "cuda" if device == "cuda" else "torch"
    hmin = mesh["heights"].abs().min(1).values.cpu()
    rec = Recorder(W, hmin, float(hmin.median()), tets)
    ways = {"plain": plain_weights, "guarded": vdensity.colour_weights}
    images, per_way = {}, {}
    for k, (way, fn) in enumerate(ways.items()):
        p = {key: v.clone().requires_grad_(backward) for key, v in params.items()}
        with patched(trainer, "unit_sum", fn):
            with rec.on(way, stats=k == 0), torch.set_grad_enabled(backward):
                img = trainer.render_vertex(mesh, p, cam, background, backend=backend, colour_term=colour_term)
            bad_pix = torch.nonzero(~torch.isfinite(img).all(-1).reshape(-1))[:, 0].tolist()
            per_way[way] = {"nonfinite_colour_hits": rec.nonfinite_colour.get(way, 0),
                            "nonfinite_pixels": [[q // W, q % W] for q in bad_pix]}
            if backward:
                img.sum().backward()
                per_way[way]["backward"] = {
                    "image_nonfinite": int((~torch.isfinite(img)).sum()),
                    **{key: {"nonfinite": int((~torch.isfinite(v.grad)).sum()), "size": int(v.grad.numel())}
                       for key, v in p.items()}}
        images[way] = img.detach().reshape(-1, 3).cpu()
        del img, p
        if device == "cuda":
            torch.cuda.empty_cache()
    both = torch.isfinite(images["plain"]).all(1) & torch.isfinite(images["guarded"]).all(1)
    d = (images["plain"][both] - images["guarded"][both]).abs()
    rec.smallest.sort(key=lambda r: min(abs(r["sum_in"]), abs(r["sum_out"])))
    _, _, _, w2c, K = rays(mesh, cam, device)
    report = {"format": FORMAT, "dump": str(dump), "device": device, "iteration": int(z["iteration"]),
              "view": int(z["view"]), "colour_term": colour_term, "tets": int(len(z["tets"])),
              "height_min_median": rec.hmed, "jitter": "jitter" in z.files, "counts": rec.counts,
              "abs_sum_min": rec.sum_min, "ways": per_way,
              "image_diff_max_on_finite": float(d.max()) if len(d) else 0.0,
              "pixels_differing": int((d > 0).any(1).sum()) if len(d) else 0,
              "smallest_sums": rec.smallest[:LIST], "nonfinite_plain_hits": list(rec.bad.values())[:LIST],
              "watched": {str(t): {"render": rec.watch_rows[t]} for t in tets}}
    if tets:
        cpu = cpu_tet_hits(z, cam, list(tets), colour_term)
        for t in tets:
            report["watched"][str(t)]["cpu"] = cpu[t]
    if "grad_density" in z.files:
        bad_v = np.nonzero(~np.isfinite(z["grad_density"]))[0]
        uv = project(z["vertices"][bad_v], w2c.cpu().numpy(), K.cpu().numpy()) if len(bad_v) else np.zeros((0, 2))
        report["nonfinite_grad_vertices"] = {
            "vertices": int(len(bad_v)),
            "pixel_box": None if not len(bad_v) else [float(uv[:, 1].min()), float(uv[:, 1].max()),
                                                     float(uv[:, 0].min()), float(uv[:, 0].max())],
            "pixel_median": None if not len(bad_v) else [float(np.median(uv[:, 1])), float(np.median(uv[:, 0]))]}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--build-dir")
    ap.add_argument("--colour-term")
    ap.add_argument("--tet", type=int, action="append", default=[])
    ap.add_argument("--backward", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    if args.device == "cuda" and not args.build_dir:
        print("vcol_nonfinite: --device cuda needs --build-dir", file=sys.stderr)
        return 2
    try:
        report = analyse(Path(args.dump), args.colour_term, args.backward, args.device,
                         Path(args.build_dir) if args.build_dir else None, args.tet)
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
