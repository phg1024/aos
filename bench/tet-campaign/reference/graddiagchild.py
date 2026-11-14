"""graddiag's child: renders the analysed lego jobs' params again with tetref, in float64 as gradcheck's
truth does and in float32 as the worst variant does, and records per tet and per segment what
graddiag.analyse_job needs. graddiag.py runs it confined (landlock.py, with the card); it is not run by
hand.

    python3 -I graddiagchild.py SPEC

SPEC is JSON:
- "inputs": graddiag's inputs (gradcheck's cases), with marks/<job id>.npz per job: "bad_tets", the tets
  any quantity's bad elements lie in, and "flips" [H * W], in how many of each pixel's channels the
  training loss's L1 sign differs between the variant and the truth;
- "out", "device", "mesh" (relative to inputs), "truth_chunk_rows";
- "variant": the worst variant's "sort", "scan" and "chunk_rows";
- "jobs": gradcheck's job entries, each with "marks".
Per job, <out>/<job id>.npz, for each precision p in f64 (the truth's settings) and f32 (the variant's):
- per tet [T]: p_count (segments), p_sum_len, p_sum_tau, p_flips (the flipped channels of the pixels its
  segments cross), p_max_log_t (the log transmittance at its least occluded entry; -inf without a
  segment) and p_min_len (inf without one);
- per segment of a marked tet: p_seg_pix (row-major), p_seg_tet, p_seg_log_t, p_seg_tau, p_seg_len.
Each render is tetref's own, with vectorized.composite wrapped: the wrapper recomputes each segment's
log transmittance with the render's order, runs and scan, records, then calls composite unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import tetmesh  # noqa: E402

TET_KEYS = ("count", "sum_len", "sum_tau", "flips", "max_log_t", "min_len")
SEG_KEYS = {"seg_pix": np.int64, "seg_tet": np.int64, "seg_log_t": np.float64, "seg_tau": np.float64,
            "seg_len": np.float64}


def recording(torch, vectorized, composite, n_tets: int, keep, flips, device):
    """(composite wrapped, its per-tet sums {TET_KEYS: [T] float64}, its marked segments {SEG_KEYS: [arrays]})."""
    f64 = torch.float64
    rec = {k: torch.zeros(n_tets, dtype=f64, device=device) for k in TET_KEYS}
    rec["max_log_t"].fill_(-float("inf"))
    rec["min_len"].fill_(float("inf"))
    segs = {k: [] for k in SEG_KEYS}
    offset = [0]  # the band's first pixel: render composites the bands in order

    def wrapped(pix, t_in, length, tet, sigma, rgb, n_pixels, background, sort="two", scan="float64", *rest):
        with torch.no_grad():
            o = vectorized.order(pix, t_in, sort)
            p, ln, tt = pix[o], length[o], tet[o]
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
            m = keep[tt]
            for k, v in (("seg_pix", gp), ("seg_tet", tt), ("seg_log_t", log_t), ("seg_tau", tau64), ("seg_len", ln64)):
                segs[k].append(v[m].cpu().numpy())
        offset[0] += n_pixels
        return composite(pix, t_in, length, tet, sigma, rgb, n_pixels, background, sort, scan, *rest)

    return wrapped, rec, segs


def main(argv: list) -> int:
    import torch
    from tetref import vectorized

    spec = json.loads(argv[0])
    inputs, out, device = Path(spec["inputs"]), Path(spec["out"]), spec["device"]
    mesh = tetmesh.load(inputs / spec["mesh"])
    vertices = torch.as_tensor(mesh.vertices, device=device)
    tets = torch.as_tensor(mesh.tets, dtype=torch.long, device=device)
    n_tets = len(mesh.tets)
    dtypes = {"f64": torch.float64, "f32": torch.float32}
    prepared = {p: vectorized.prepare(vertices, tets, dtype=d, device=device) for p, d in dtypes.items()}
    variant = spec["variant"]
    settings = {"f64": {"chunk_rows": spec["truth_chunk_rows"]},
                "f32": {k: variant[k] for k in ("sort", "scan", "chunk_rows")}}
    original = vectorized.composite
    for job in spec["jobs"]:
        with np.load(inputs / job["marks"]) as z:
            bad_tets, flips_np = z["bad_tets"], z["flips"]
        with np.load(inputs / job["params"]) as z:
            density, sh = z["density"], z["sh"]
        camera = {"w2c": np.asarray(job["camera"]["w2c"]), "K": np.array(job["camera"]["K"], dtype=np.float64),
                  "width": int(job["camera"]["width"]), "height": int(job["camera"]["height"])}
        keep = torch.zeros(n_tets, dtype=torch.bool, device=device)
        keep[torch.as_tensor(bad_tets, dtype=torch.long, device=device)] = True
        flips = torch.as_tensor(flips_np, dtype=torch.float64, device=device)
        result = {}
        for p, dtype in dtypes.items():
            wrapped, rec, segs = recording(torch, vectorized, original, n_tets, keep, flips, device)
            params = {"density": torch.tensor(density, dtype=dtype, device=device),
                      "sh": torch.tensor(sh, dtype=dtype, device=device)}
            vectorized.composite = wrapped
            try:
                with torch.no_grad():
                    vectorized.render(prepared[p], params, camera, **settings[p])
            finally:
                vectorized.composite = original
            result.update({f"{p}_{k}": v.cpu().numpy() for k, v in rec.items()})
            result.update({f"{p}_{k}": np.concatenate(v).astype(t) if v else np.zeros(0, t)
                           for k, v in segs.items() for t in (SEG_KEYS[k],)})
            if device == "cuda":
                torch.cuda.empty_cache()
        np.savez(out / f"{job['id']}.npz", **result)
    (out / "done.json").write_text(json.dumps({"jobs": [j["id"] for j in spec["jobs"]]}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
