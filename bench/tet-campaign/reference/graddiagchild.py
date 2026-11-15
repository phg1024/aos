"""graddiag's child: renders the analysed jobs' params again with tetref, in float64 as gradcheck's truth does
and in float32 as the job's variant does, and records per tet, per pixel and per segment what
graddiag.analyse_job needs. graddiag.py runs it confined (landlock.py, with the card); it is not run by hand.

    python3 -I graddiagchild.py SPEC

SPEC is JSON:
- "inputs": graddiag's inputs (gradcheck's cases), with marks/<job id>.npz per job: "bad_tets", the tets
  any gradient's bad elements lie in; "bad_pixels", the pixels (row-major) with a bad image channel;
  "flips" [H * W], in how many of each pixel's channels the training loss's L1 sign differs between the
  variant and the truth; "margin" [T], each tet's smallest |colour| before the clamp at 0;
- "out", "device", "truth_chunk_rows";
- "jobs": gradcheck's job entries, each with "marks" and "variant" (its "sort", "scan" and "chunk_rows").
Per job, <out>/<job id>.npz, for each precision p in f64 (the truth's settings) and f32 (the variant's):
- per tet [T]: p_count (segments), p_sum_len, p_sum_tau, p_flips (the flipped channels of the pixels its
  segments cross), p_max_log_t (the log transmittance at its least occluded entry; -inf without a
  segment) and p_min_len (inf without one);
- per pixel [H * W]: p_pix_count (segments: 0 is a ray that misses the mesh, background only),
  p_pix_sum_tau, p_pix_margin (the smallest clamp margin among its tets; inf without one); and for f64
  only, p_pix_graze and p_pix_edge (inf without a segment): over its segments, the least distance at
  which the ray runs along a face plane (GRAZE) and the least distance from an edge where it enters or
  leaves a tet (EDGE), each over the coordinates' scale |origin| + the segment's exit;
- per segment of a marked tet or pixel: p_seg_pix, p_seg_tet, p_seg_log_t, p_seg_tau, p_seg_len, and for
  f64 p_seg_graze and p_seg_edge.
GRAZE: a face's plane distances at the segment's entry and exit are |b - n . x|; a ray within float32
rounding of that plane along the whole segment has both near 0, so a segment's graze is the least, over
its faces, of the larger of the two. EDGE: at entry (and at exit) one face's distance is 0 by
construction; the second smallest is the distance to the nearest edge through it.
Each render is tetref's own, with vectorized.camera_rays and vectorized.composite wrapped: the first keeps
the rays, the second recomputes each segment's log transmittance with the render's own order, runs and
scan, records, then calls composite unchanged. The geometry measures use the float64 mesh.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tetmesh  # noqa: E402

TET_KEYS = ("count", "sum_len", "sum_tau", "flips", "max_log_t", "min_len")
PIX_KEYS = ("pix_count", "pix_sum_tau", "pix_margin")
GEOMETRY_PIX_KEYS = ("pix_graze", "pix_edge")
SEG_KEYS = {"seg_pix": np.int64, "seg_tet": np.int64, "seg_log_t": np.float64, "seg_tau": np.float64,
            "seg_len": np.float64}
GEOMETRY_SEG_KEYS = {"seg_graze": np.float64, "seg_edge": np.float64}


def geometry(torch, mesh64: dict, origin, dirs, gp, tt, t0, ln):
    """(graze, edge) per segment, each over |origin| + its exit: see the module docstring."""
    f64 = torch.float64
    o, d = origin.to(f64), dirs.to(f64)[gp]
    n = mesh64["normals"][tt]  # [M, 4, 3]
    nd = (n * d[:, None, :]).sum(-1)
    room = mesh64["offsets"][tt] - (n * o).sum(-1)
    t0, t1 = t0.to(f64), (t0 + ln).to(f64)
    din, dout = (room - t0[:, None] * nd).abs(), (room - t1[:, None] * nd).abs()
    scale = o.norm() + t1
    graze = torch.maximum(din, dout).min(1).values / scale
    edge = torch.minimum(din.sort(1).values[:, 1], dout.sort(1).values[:, 1]) / scale
    return graze, edge


def recording(torch, vectorized, composite, n_tets: int, n_pixels: int, keep_tet, keep_pix, flips, margin, device,
              rays: dict, mesh64: dict | None):
    """(composite wrapped, its per-tet and per-pixel records {key: tensor}, its marked segments {key: [arrays]}).
    With mesh64, the geometry measures too."""
    f64 = torch.float64
    rec = {k: torch.zeros(n_tets, dtype=f64, device=device) for k in TET_KEYS}
    rec["max_log_t"].fill_(-float("inf"))
    rec["min_len"].fill_(float("inf"))
    pix_keys = PIX_KEYS + (GEOMETRY_PIX_KEYS if mesh64 is not None else ())
    rec.update({k: torch.zeros(n_pixels, dtype=f64, device=device) for k in pix_keys})
    for k in pix_keys[2:]:
        rec[k].fill_(float("inf"))
    seg_keys = dict(SEG_KEYS, **(GEOMETRY_SEG_KEYS if mesh64 is not None else {}))
    segs = {k: [] for k in seg_keys}
    offset = [0]  # the band's first pixel: render composites the bands in order

    def wrapped(pix, t_in, length, tet, sigma, rgb, n_band, background, sort="two", scan="float64", *rest):
        with torch.no_grad():
            o = vectorized.order(pix, t_in, sort)
            p, t0, ln, tt = pix[o], t_in[o], length[o], tet[o]
            first, run = vectorized.runs(p)
            tau = sigma[tt] * ln
            scan_of = vectorized.log_transmittance_float64 if scan == "float64" else vectorized.log_transmittance_float32
            log_t = scan_of(tau, first, run)[0].to(f64)
            ln64, tau64, gp = ln.to(f64), tau.to(f64), p + offset[0]
            rec["count"].index_add_(0, tt, torch.ones_like(ln64))
            rec["sum_len"].index_add_(0, tt, ln64)
            rec["sum_tau"].index_add_(0, tt, tau64)
            rec["flips"].index_add_(0, tt, flips[gp])
            rec["max_log_t"].scatter_reduce_(0, tt, log_t, "amax")
            rec["min_len"].scatter_reduce_(0, tt, ln64, "amin")
            rec["pix_count"].index_add_(0, gp, torch.ones_like(ln64))
            rec["pix_sum_tau"].index_add_(0, gp, tau64)
            rec["pix_margin"].scatter_reduce_(0, gp, margin[tt], "amin")
            got = {"seg_pix": gp, "seg_tet": tt, "seg_log_t": log_t, "seg_tau": tau64, "seg_len": ln64}
            if mesh64 is not None:
                graze, edge = geometry(torch, mesh64, rays["origin"], rays["dirs"], gp, tt, t0, ln)
                rec["pix_graze"].scatter_reduce_(0, gp, graze, "amin")
                rec["pix_edge"].scatter_reduce_(0, gp, edge, "amin")
                got.update(seg_graze=graze, seg_edge=edge)
            m = keep_tet[tt] | keep_pix[gp]
            for k, v in got.items():
                segs[k].append(v[m].cpu().numpy())
        offset[0] += n_band
        return composite(pix, t_in, length, tet, sigma, rgb, n_band, background, sort, scan, *rest)

    return wrapped, rec, segs, seg_keys


def main(argv: list) -> int:
    import torch
    from tetref import vectorized

    spec = json.loads(argv[0])
    inputs, out, device = Path(spec["inputs"]), Path(spec["out"]), spec["device"]
    cases = json.loads((inputs / "cases.json").read_text())
    dtypes = {"f64": torch.float64, "f32": torch.float32}
    original, original_rays = vectorized.composite, vectorized.camera_rays
    prepared, current = None, None
    for job in spec["jobs"]:
        if job["mesh"] != current:
            prepared = None  # free the last mesh's before preparing the next
            mesh = tetmesh.load(inputs / cases["meshes"][job["mesh"]])
            vertices = torch.as_tensor(mesh.vertices, device=device)
            tets = torch.as_tensor(mesh.tets, dtype=torch.long, device=device)
            prepared = {p: vectorized.prepare(vertices, tets, dtype=d, device=device) for p, d in dtypes.items()}
            n_tets, current = len(mesh.tets), job["mesh"]
        variant = job["variant"]
        settings = {"f64": {"chunk_rows": spec["truth_chunk_rows"]},
                    "f32": {k: variant[k] for k in ("sort", "scan", "chunk_rows")}}
        with np.load(inputs / job["marks"]) as z:
            marks = {k: z[k] for k in z.files}
        with np.load(inputs / job["params"]) as z:
            density, sh = z["density"], z["sh"]
        camera = {"w2c": np.asarray(job["camera"]["w2c"]), "K": np.array(job["camera"]["K"], dtype=np.float64),
                  "width": int(job["camera"]["width"]), "height": int(job["camera"]["height"])}
        n_pixels = camera["width"] * camera["height"]
        keep_tet = torch.zeros(n_tets, dtype=torch.bool, device=device)
        keep_tet[torch.as_tensor(marks["bad_tets"], dtype=torch.long, device=device)] = True
        keep_pix = torch.zeros(n_pixels, dtype=torch.bool, device=device)
        keep_pix[torch.as_tensor(marks["bad_pixels"], dtype=torch.long, device=device)] = True
        flips = torch.as_tensor(marks["flips"], dtype=torch.float64, device=device)
        margin = torch.as_tensor(marks["margin"], dtype=torch.float64, device=device)
        result = {}
        for p, dtype in dtypes.items():
            rays = {}

            def keep_rays(*args, **kw):
                got = original_rays(*args, **kw)
                rays.update(origin=got[0], dirs=got[1])
                return got

            wrapped, rec, segs, seg_keys = recording(torch, vectorized, original, n_tets, n_pixels, keep_tet,
                                                     keep_pix, flips, margin, device, rays,
                                                     prepared["f64"] if p == "f64" else None)
            params = {"density": torch.tensor(density, dtype=dtype, device=device),
                      "sh": torch.tensor(sh, dtype=dtype, device=device)}
            vectorized.composite, vectorized.camera_rays = wrapped, keep_rays
            try:
                with torch.no_grad():
                    vectorized.render(prepared[p], params, camera, **settings[p])
            finally:
                vectorized.composite, vectorized.camera_rays = original, original_rays
            result.update({f"{p}_{k}": v.cpu().numpy() for k, v in rec.items()})
            result.update({f"{p}_{k}": np.concatenate(v).astype(t) if v else np.zeros(0, t)
                           for k, v in segs.items() for t in (seg_keys[k],)})
            if device == "cuda":
                torch.cuda.empty_cache()
        np.savez(out / f"{job['id']}.npz", **result)
    (out / "done.json").write_text(json.dumps({"jobs": [j["id"] for j in spec["jobs"]]}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
