"""Per-pixel segment dump of reference/start2 against tetref: the diagnosis of card_start2's misses (S6). For the
node's campaign GPU, under the same NVML cap as card_start2 (its parent); never on the Mac (test_start2.py has the CPU
side of the helpers).

    python3 -I dump_start2.py --build BUILD --scene NAME:MESH.npz:MODEL.npz [--scene ...]
        --target NAME:LAYOUT:POSE [--target ...] --out REPORT.json
        [--cap-mib 7600] [--vertex-cull 0] [--pixels 4] [--floor 0.01] [--repeat-pixels 3] [--seed 0]

The poses are card_start2's own (poses.draw with the same seed and counts), and POSE is the index card_start2's
problems name ("ring pose 1" is 1). LAYOUT is "vertex" (the model, start2 loaded with its vertex cull set to
--vertex-cull) or "tet" (card_start2's bake at start2's own cull).

Per target the child renders the pose through tetref (float32, the card test's chunk rows) and through start2 twice,
then picks the --pixels pixels with the largest |start2 - tetref| over --floor (vertex only) and the --repeat-pixels
pixels where start2's two frames differ most. It renders start2 twice more with fast._comp wrapped, so for every
picked pixel it reads back the card's own slots right after the walk: each hit's entry, its o_len (the optical depth
on the vertex layout, the length on the tet one), its colour g (vertex) and its tet where the walk writes one.

For an accuracy pixel it lists, segment by segment in front-to-back order, tetref's float32 arithmetic (the pixel's
candidate tets only, on the card: entry, length, the tet's smallest face height, the barycentrics at both ends, the
end logs, tau, the entering transmittance, the colour weights' branch and the contribution) and the same in float64
(the "true" values for these float32 vertices), next to start2's slots composited the kernel's way (sorted by
entry, a float32 running depth, the 1e-4 stop) and matched to tetref's segments (by tet where the slots carry one,
else by the nearest entry). It also recomputes the barycentrics, end logs and tau at start2's own entry the kernel's
way in float32 (the reciprocal of the height), so a divergence can be told apart as the entry's or the arithmetic's.
"first_divergence" is the first segment whose contribution differs by more than 1e-3.

For a repeat pixel it compares the two captured runs: whether the slots hold the same (entry, o_len, g) multiset,
how many entries are tied exactly, and whether the tied slots came in a different order.

With --frames-out DIR it also saves, per target, start2's two frames and, from a third render with every band
read back after its walk (SlotStats), each pixel's hit count, an order-free hash of its slots (entry, o_len and
on the vertex layout g; not the tet, which an older vertex walk did not write) and whether two of its entries are
exactly tied: DIR/<scene>-<layout>-<pose>.npz. Two such directories from two builds are compared on the CPU,

    python3 -I dump_start2.py --compare OLD_DIR NEW_DIR

which reports per target whether the walks agree (the same counts and slot hashes at every pixel) and how far the
frames differ at the tied pixels and at the others. Use --pixels 0 --repeat-pixels 0 for frames alone.

The report (--out, JSON) and one stdout line per pixel. Exit status: 0 ran, 1 the child failed, 2 refused.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

TESTS = Path(__file__).resolve().parent
CAMPAIGN = TESTS.parents[0]
sys.path.insert(0, str(CAMPAIGN / "reference"))
sys.path.insert(0, str(TESTS))

import card_start2  # noqa: E402

LAYOUTS = ("vertex", "tet")
DIVERGE = 1e-3  # a segment's contribution differing by more than this is a divergence
STOP_TAU = 9.2104  # composite_kernel's kStopTau


def parse_target(text: str) -> tuple:
    parts = text.split(":")
    if len(parts) != 3 or not parts[0] or parts[1] not in LAYOUTS or not parts[2].isdigit():
        raise argparse.ArgumentTypeError(f"--target is NAME:vertex|tet:POSE, not {text!r}")
    return parts[0], parts[1], int(parts[2])


def pick_pixels(got: np.ndarray, want: np.ndarray, n: int, floor: float) -> list:
    """The n pixels (row, col, diff) with the largest max-channel |got - want| over floor, both clamped to [0, 1] as
    renderdiff.compare_frame clamps them."""
    d = np.abs(np.clip(got.astype(np.float64), 0, 1) - np.clip(want.astype(np.float64), 0, 1)).max(-1)
    flat = np.argsort(-d, axis=None, kind="stable")[:max(0, n)]
    W = d.shape[1]
    return [(int(i // W), int(i % W), float(d.flat[i])) for i in flat if d.flat[i] > floor]


def f32_bits(x) -> np.ndarray:
    return np.asarray(x, np.float32).view(np.int32).astype(np.int64)


class Capture:
    """Wraps start2's fast.fuse_bands and fast._comp: for each pixel (flat index r * W + c) of pixels, the band's
    slots right after its walk and before its composite (counts, o_t, o_len, o_tet when written, o_g on the vertex
    layout), read after a device synchronisation. Restores both on exit."""

    def __init__(self, fast, pixels, torch):
        self.fast, self.pixels, self.torch = fast, sorted(set(pixels)), torch
        self.got = {}

    def __enter__(self):
        self.fuse, self.comp = self.fast.fuse_bands, self.fast._comp
        cap = self

        def fuse(state, dirs_all, origin, boxes, verts, rows, width, *a, **kw):
            cap.rows, cap.width, cap.k = list(rows), int(width), 0
            return cap.fuse(state, dirs_all, origin, boxes, verts, rows, width, *a, **kw)

        def comp(state, i, *a, **kw):
            row0, row1 = cap.rows[cap.k]
            cap.k += 1
            W = cap.width
            for p in cap.pixels:
                if row0 * W <= p < row1 * W:
                    cap.torch.cuda.synchronize()
                    cap.got[p] = cap.read(state, i, p - row0 * W)
            return cap.comp(state, i, *a, **kw)

        self.fast.fuse_bands, self.fast._comp = fuse, comp
        return self

    def read(self, state, i, local: int) -> dict:
        counts, o_tet, o_t, o_len = state["buffers"][i]
        S = self.fast.STRIDE
        n = int(counts[local])
        m, base = min(n, S), local * S
        out = {"n": n, "t": o_t[base:base + m].cpu().numpy(), "len": o_len[base:base + m].cpu().numpy(),
               "tet": o_tet[base:base + m].cpu().numpy() if o_tet.numel() > 1 else None, "g": None}
        if state.get("vertex"):
            out["g"] = state["gbuf"][i][base * 3:(base + m) * 3].reshape(m, 3).cpu().numpy()
        return out

    def __exit__(self, *exc):
        self.fast.fuse_bands, self.fast._comp = self.fuse, self.comp
        return False


class SlotStats:
    """Wraps start2's fast.fuse_bands and fast._comp like Capture, for every band of a frame: after the band's walk
    and before its composite, each pixel's hit count, an order-free hash of its slots (the int64 wrapping sum over
    its slots of entry bits x HASH[0] + o_len bits x HASH[1] + the three g bits x HASH[2:]) and whether two of its
    entries are exactly equal, computed on the card in chunks of CHUNK pixels. frame() is the [H * W] arrays."""

    HASH = (1000003, 2654435761, 97, 1009, 10007)
    CHUNK = 4096

    def __init__(self, fast, torch):
        self.fast, self.torch = fast, torch
        self.parts = []

    def __enter__(self):
        self.fuse, self.comp = self.fast.fuse_bands, self.fast._comp
        st = self

        def fuse(state, dirs_all, origin, boxes, verts, rows, width, *a, **kw):
            st.rows, st.width, st.k = list(rows), int(width), 0
            return st.fuse(state, dirs_all, origin, boxes, verts, rows, width, *a, **kw)

        def comp(state, i, *a, **kw):
            row0, row1 = st.rows[st.k]
            st.k += 1
            st.parts.append((row0, st.band(state, i, (row1 - row0) * st.width)))
            return st.comp(state, i, *a, **kw)

        self.fast.fuse_bands, self.fast._comp = fuse, comp
        return self

    def band(self, state, i, pixels: int):
        torch = self.torch
        counts, _, o_t, o_len = state["buffers"][i]
        S = self.fast.STRIDE
        gbuf = state["gbuf"][i] if state.get("vertex") else None
        n_all, h_all, tie_all = [], [], []
        lane = torch.arange(S, device=o_t.device)
        for c0 in range(0, pixels, self.CHUNK):
            c1 = min(c0 + self.CHUNK, pixels)
            n = counts[c0:c1].clamp(max=S).long()
            valid = lane[None, :] < n[:, None]
            t = o_t[c0 * S:c1 * S].view(-1, S)
            srt = torch.where(valid, t, torch.full_like(t, float("inf"))).sort(1).values
            tie = ((srt[:, 1:] == srt[:, :-1]) & torch.isfinite(srt[:, 1:])).any(1)
            h = t.view(torch.int32).long() * self.HASH[0] + o_len[c0 * S:c1 * S].view(-1, S).view(torch.int32).long() \
                * self.HASH[1]
            if gbuf is not None:
                g = gbuf[c0 * S * 3:c1 * S * 3].view(-1, S, 3).view(torch.int32).long()
                h = h + (g * torch.as_tensor(self.HASH[2:], device=g.device)).sum(-1)
            h = torch.where(valid, h, torch.zeros_like(h)).sum(1)
            n_all.append(counts[c0:c1].cpu())
            h_all.append(h.cpu())
            tie_all.append(tie.cpu())
        return torch.cat(n_all).numpy(), torch.cat(h_all).numpy(), torch.cat(tie_all).numpy()

    def frame(self, H: int, W: int) -> dict:
        out = {"counts": np.zeros(H * W, np.int32), "hash": np.zeros(H * W, np.int64), "tie": np.zeros(H * W, bool)}
        for row0, (n, h, tie) in self.parts:
            sl = slice(row0 * W, row0 * W + len(n))
            out["counts"][sl], out["hash"][sl], out["tie"][sl] = n, h, tie
        return out

    def __exit__(self, *exc):
        self.fast.fuse_bands, self.fast._comp = self.fuse, self.comp
        return False


def compare_frames(old_dir: Path, new_dir: Path) -> list:
    """Per target saved in both directories: whether the walks agree (counts and slot hashes at every pixel, where
    both runs read every band back), and the largest frame difference at the tied pixels and at the others."""
    out = []
    for new_path in sorted(Path(new_dir).glob("*.npz")):
        old_path = Path(old_dir) / new_path.name
        if not old_path.is_file():
            continue
        a, b = np.load(old_path), np.load(new_path)
        tie = a["tie"] | b["tie"]
        d = np.abs(a["frame_a"].astype(np.float64) - b["frame_a"].astype(np.float64)).max(-1).reshape(-1)
        rec = {"target": new_path.stem, "walk_counts_equal": bool(np.array_equal(a["counts"], b["counts"])),
               "walk_slots_equal": bool(np.array_equal(a["hash"], b["hash"])),
               "pixels": int(d.size), "tied_pixels": int(tie.sum()), "differing_pixels": int((d > 0).sum()),
               "differing_untied": int(((d > 0) & ~tie).sum()),
               "max_diff_tied": float(d[tie].max()) if tie.any() else 0.0,
               "max_diff_untied": float(d[~tie].max()) if (~tie).any() else 0.0,
               "repeat_old": float(np.abs(a["frame_a"] - a["frame_b"]).max()),
               "repeat_new": float(np.abs(b["frame_a"] - b["frame_b"]).max())}
        out.append(rec)
    return out


def ref_segments(tetref, vertices, tets, cand, vlog, vsh, cam, r: int, c: int, dtype, device, torch,
                 background: float) -> dict:
    """tetref's render_vertex for pixel (r, c) alone, on its candidate tets cand (ascending ids, so tied entries
    keep tet order as tetref's sort leaves them): per segment in front-to-back order, and the pixel's value."""
    from tetref import spec
    from tetref import vectorized as tv
    sub = torch.as_tensor(np.asarray(tets)[cand], dtype=torch.long, device=device)
    mesh = tv.prepare(vertices, sub, dtype=dtype, device=device)
    origin, dirs, _, _ = tv.camera_rays(cam, dtype, device)
    W = int(cam["width"])
    p = r * W + c
    tet = torch.arange(len(cand), device=device)
    pix = torch.full_like(tet, p)
    t_in, length, hit, nd, room = tv.segments(mesh, origin, dirs, pix, tet, planes=True)
    tet, t_in, length, nd, room = tet[hit], t_in[hit], length[hit], nd[hit], room[hit]
    o = torch.sort(t_in, stable=True).indices
    tet, t_in, length, nd, room = tet[o], t_in[o], length[o], nd[o], room[o]
    lam_in, lam_out = tv.plane_barycentrics(mesh, tet, t_in, length, nd, room)
    vl = torch.as_tensor(vlog, dtype=dtype, device=device)
    l_in, l_out = tv.end_logs(mesh, vl, tet, lam_in, lam_out)
    tau = tv.segment_tau(length, l_in, l_out)
    excl = torch.cumsum(tau, 0) - tau
    trans = torch.exp(-excl)
    A, B = tv.linear_segment(tau)
    rgb = tv.corner_colors(mesh, {"vertex_sh": torch.as_tensor(vsh, dtype=dtype, device=device)}, "vertex", origin)
    wi, wo = tv.colour_weights(lam_in), tv.colour_weights(lam_out)
    c_in = (wi.to(dtype)[:, :, None] * rgb[tet]).sum(1)
    c_out = (wo.to(dtype)[:, :, None] * rgb[tet]).sum(1)
    seg = (trans * (A - B)).to(dtype)[:, None] * c_in + (trans * B).to(dtype)[:, None] * c_out
    value = seg.sum(0) + background * torch.exp(-tau.sum()).to(dtype)

    def plain(lam):
        s = lam.sum(1)
        return (((s - 1).abs() <= spec.LAM_SLACK) & ((lam >= -spec.LAM_SLACK) & (lam <= 1 + spec.LAM_SLACK)).all(1))

    h = mesh["heights"][tet]
    n = lambda x: x.detach().cpu().numpy()  # noqa: E731
    return {"tet": np.asarray(cand)[n(tet)], "t_in": n(t_in), "length": n(length), "nd": n(nd), "room": n(room),
            "h": n(h), "hmin": n(h.abs().min(1).values), "lam_in": n(lam_in), "lam_out": n(lam_out),
            "l_in": n(l_in), "l_out": n(l_out), "tau": n(tau), "trans": n(trans), "contrib": n(seg),
            "plain_in": n(plain(lam_in)), "plain_out": n(plain(lam_out)), "value": n(value)}


def kernel_tau_at(seg: dict, j: int, t: float, vlog_corners: np.ndarray) -> dict:
    """start2's vertex_hit arithmetic in float32 for tetref's segment j entered at t (start2's own entry) with
    tetref's exit kept: the barycentrics (room - t nd) * (1 / h), the end logs and tau."""
    f = np.float32
    room, nd, h = seg["room"][j].astype(f), seg["nd"][j].astype(f), seg["h"][j].astype(f)
    t = f(t)
    t_end = f(f(seg["t_in"][j]) + f(seg["length"][j]))
    inv_h = (f(1) / h).astype(f)
    lam_in = ((room - (t * nd).astype(f)).astype(f) * inv_h).astype(f)
    lam_out = ((room - (t_end * nd).astype(f)).astype(f) * inv_h).astype(f)
    lc = np.clip(vlog_corners.astype(f), -30, 30)
    a = f(np.clip(f((lam_in * lc).sum(dtype=f)), -30, 30))
    b = f(np.clip(f((lam_out * lc).sum(dtype=f)), -30, 30))
    q = f(b - a)
    ph = f(1 + q / 2 + q * q / 6) if abs(q) < 1e-4 else f(np.expm1(q) / q)
    length = f(t_end - t)
    return {"lam_in": lam_in.tolist(), "l_in": float(a), "l_out": float(b), "tau": float(f(length * f(np.exp(a)) * ph))}


def slot_composite(slots: dict, background: float) -> dict:
    """start2's composite of one pixel's captured vertex slots, the kernel's way: sorted by entry (then tet where the
    slots carry one, else slot order), a float32 running depth, T_in = exp(-depth before), the 1e-4 stop."""
    t, tau, g = slots["t"], slots["len"], slots["g"]
    second = slots["tet"] if slots["tet"] is not None else np.arange(len(t))
    o = np.lexsort((second, t))
    f = np.float32
    S, keep = f(0), f(0)
    trans = np.zeros(len(t), np.float32)
    contrib = np.zeros((len(t), 3), np.float32)
    total = np.zeros(3, np.float32)
    for k, i in enumerate(o):
        before = S
        S = f(S + f(tau[i]))
        if before <= STOP_TAU:
            trans[k] = f(np.exp(-before))
            contrib[k] = (trans[k] * g[i]).astype(f)
            total += contrib[k]
            keep = S
    value = total + f(background) * f(np.exp(-keep))
    return {"order": o, "t": t[o], "tau": tau[o], "g": g[o], "tet": None if slots["tet"] is None else slots["tet"][o],
            "trans": trans, "contrib": contrib, "value": value}


def match(ref: dict, s2: dict) -> list:
    """For each of tetref's segments, the index into s2's sorted slots of the same hit, or None: by tet when the slots
    carry one, else the nearest unused entry (ties by the nearest tau)."""
    out = []
    if s2["tet"] is not None:
        where = {int(k): i for i, k in enumerate(s2["tet"])}
        return [where.get(int(k)) for k in ref["tet"]]
    used = np.zeros(len(s2["t"]), bool)
    for j in range(len(ref["t_in"])):
        if used.all():
            out.append(None)
            continue
        dt = np.abs(s2["t"].astype(np.float64) - float(ref["t_in"][j]))
        dtau = np.abs(np.log(np.maximum(s2["tau"].astype(np.float64), 1e-30) / max(float(ref["tau"][j]), 1e-30)))
        cost = np.where(used, np.inf, dt + 1e-12 * dtau)
        i = int(np.argmin(cost))
        scale = max(abs(float(ref["t_in"][j])), 1e-3)
        if dt[i] <= 1e-4 * scale:
            used[i] = True
            out.append(i)
        else:
            out.append(None)
    return out


def diagnose_pixel(ref32: dict, ref64: dict, s2: dict, vlog: np.ndarray, tets: np.ndarray) -> dict:
    """Segment by segment: tetref float32, float64 and start2's slots; the first divergence over DIVERGE."""
    m = match(ref32, s2)
    by_tet64 = {int(k): j for j, k in enumerate(ref64["tet"])}
    rows, first = [], None
    for j in range(len(ref32["t_in"])):
        i = m[j]
        tet = int(ref32["tet"][j])
        j64 = by_tet64.get(tet)
        row = {"k": j, "tet": tet, "t_in": float(ref32["t_in"][j]), "length": float(ref32["length"][j]),
               "hmin": float(ref32["hmin"][j]), "lam_in": ref32["lam_in"][j].tolist(),
               "lam_out": ref32["lam_out"][j].tolist(), "l_in": float(ref32["l_in"][j]),
               "l_out": float(ref32["l_out"][j]), "tau": float(ref32["tau"][j]), "trans": float(ref32["trans"][j]),
               "contrib": ref32["contrib"][j].tolist(), "plain": [bool(ref32["plain_in"][j]),
                                                                  bool(ref32["plain_out"][j])],
               "f64": None if j64 is None else {
                   "t_in": float(ref64["t_in"][j64]), "lam_in": ref64["lam_in"][j64].tolist(),
                   "l_in": float(ref64["l_in"][j64]), "l_out": float(ref64["l_out"][j64]),
                   "tau": float(ref64["tau"][j64]), "contrib": ref64["contrib"][j64].tolist()},
               "start2": None}
        if i is not None:
            t2 = float(s2["t"][i])
            row["start2"] = {"slot": i, "t_in": t2, "t_ulps": int(f32_bits(t2) - f32_bits(ref32["t_in"][j])),
                             "tau": float(s2["tau"][i]), "trans": float(s2["trans"][i]), "g": s2["g"][i].tolist(),
                             "contrib": s2["contrib"][i].tolist(),
                             "kernel_at_start2_entry": kernel_tau_at(ref32, j, t2, vlog[tets[tet]])}
            diff = float(np.abs(np.asarray(row["contrib"]) - s2["contrib"][i]).max())
        else:
            diff = float(np.abs(ref32["contrib"][j]).max())
        row["contrib_diff"] = diff
        rows.append(row)
        if first is None and diff > DIVERGE:
            first = j
    matched = {i for i in m if i is not None}
    extra = [{"slot": i, "t_in": float(s2["t"][i]), "tau": float(s2["tau"][i]), "contrib": s2["contrib"][i].tolist()}
             for i in range(len(s2["t"])) if i not in matched]
    big_extra = [e for e in extra if max(abs(x) for x in e["contrib"]) > DIVERGE]
    return {"segments": rows, "first_divergence": first, "start2_unmatched": extra,
            "start2_unmatched_over": len(big_extra), "ref_segments": len(ref32["t_in"]), "start2_slots": len(s2["t"]),
            "values": {"tetref_dump": ref32["value"].tolist(), "f64": ref64["value"].tolist(),
                       "start2_emulated": s2["value"].tolist()}}


def compare_runs(a: dict, b: dict) -> dict:
    """Two captured runs of one pixel's slots: the same multiset of (entry, o_len, g)? exact entry ties, and whether
    the tied slots came in a different order."""
    def rows(s):
        g = s["g"] if s["g"] is not None else np.zeros((len(s["t"]), 3), np.float32)
        return np.column_stack([s["t"], s["len"], g]).astype(np.float32)
    ra, rb = rows(a), rows(b)
    same = ra.shape == rb.shape and np.array_equal(ra[np.lexsort(ra.T[::-1])], rb[np.lexsort(rb.T[::-1])])
    vals, counts = np.unique(a["t"], return_counts=True)
    tied = vals[counts > 1]
    groups = []
    for v in tied[:20]:
        ia, ib = np.nonzero(a["t"] == v)[0], np.nonzero(b["t"] == v)[0]
        groups.append({"t": float(v), "len_a": a["len"][ia].tolist(), "len_b": b["len"][ib].tolist(),
                       "tet_a": None if a["tet"] is None else a["tet"][ia].tolist(),
                       "tet_b": None if b["tet"] is None else b["tet"][ib].tolist(),
                       "order_differs": not np.array_equal(ra[ia], rb[ib])})
    return {"n": [int(a["n"]), int(b["n"])], "same_multiset": bool(same), "tied_entries": int(len(tied)),
            "tied_groups": groups, "slot_order_differs": not np.array_equal(ra, rb)}


# --- the child: everything on the card ----------------------------------------------------------------------------

def load_start2(tetcand, model, layout: str, cull: float):
    """start2 loaded on model; on the vertex layout with its vertex cull set to cull (CULL_TAU_VERTEX where start2
    has one, else CULL_TAU), on the tet layout at its own cull."""
    attr = "CULL_TAU_VERTEX" if hasattr(tetcand, "CULL_TAU_VERTEX") else "CULL_TAU"
    if layout != "vertex":
        return tetcand.load(tetcand.prepare(model))
    shipped = getattr(tetcand, attr)
    setattr(tetcand, attr, cull)
    try:
        return tetcand.load(tetcand.prepare(model))
    finally:
        setattr(tetcand, attr, shipped)


def child_target(name, layout, pose, scene, tetcand, args, torch) -> dict:
    import tetref
    import tetref.vectorized  # noqa: F401 - camera_rays and screen_boxes
    from tetref import spec
    mesh, params, drawn = scene["mesh"], scene["params"], scene["drawn"]
    cls, cam, _ = drawn["poses"][pose]
    dev = torch.device(card_start2.DEVICE)
    arrays = ({"vertex_log_density": params["vertex_log_density"], "vertex_sh": params["vertex_sh"]}
              if layout == "vertex" else card_start2.tet_bake(mesh.tets, params["vertex_log_density"],
                                                              params["vertex_sh"]))
    model = {"vertices": torch.as_tensor(mesh.vertices, dtype=torch.float32, device=dev),
             "tets": torch.as_tensor(mesh.tets, dtype=torch.long, device=dev),
             "neighbors": torch.as_tensor(mesh.neighbors, dtype=torch.long, device=dev),
             **{k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in arrays.items()}, "seconds": 60.0}
    out = {"scene": name, "layout": layout, "pose": pose, "class": cls}
    with torch.no_grad():
        rows = card_start2.ref_chunk_rows(mesh.vertices, mesh.tets, cam, args.ref_pair_budget, 64)
        # tetref's own boxes (they read only the vertices and the tets), for each picked pixel's candidate tets.
        _, _, w2c, K = tetref.vectorized.camera_rays(cam, torch.float32, dev)
        boxes = tetref.vectorized.screen_boxes({"vertices": model["vertices"], "tets": model["tets"]}, w2c, K,
                                               int(cam["width"]), int(cam["height"]))
        c0, c1, r0, r1 = (x.cpu().numpy() for x in boxes)
        del boxes
        ref_mesh = tetref.prepare(model["vertices"], model["tets"], dtype=torch.float32, device=dev)
        want = tetref.render(ref_mesh, {k: model[k] for k in arrays}, cam, chunk_rows=rows).cpu().numpy()
        del ref_mesh
        torch.cuda.empty_cache()
        state = load_start2(tetcand, model, layout, args.vertex_cull)
        out["kept_tets"] = int(state["mesh"]["tets"].shape[0])
        fast = state.get("fast")
        out["card_kernels"] = fast is not None and bool(fast.get("vertex")) == (layout == "vertex")
        counter = card_start2.BandCounter(tetcand.fast)
        tetcand.fast.fuse_bands = counter
        try:
            a = tetcand.render(state, cam).cpu().numpy()
            b = tetcand.render(state, cam).cpu().numpy()
        finally:
            tetcand.fast.fuse_bands = counter.original
        out["bands"] = counter.take()
        import renderdiff
        out["metrics"] = renderdiff.compare_frame(a, want)
        out["repeat_max_abs"] = float(np.abs(a - b).max())
        acc = pick_pixels(a, want, args.pixels, args.floor) if layout == "vertex" else []
        rep = [p for p in pick_pixels(a, b, args.repeat_pixels, 0.0)]
        W = int(cam["width"])
        flat = [r * W + c for r, c, _ in acc + rep]
        caps = []
        for _ in range(2):
            with Capture(tetcand.fast, flat, torch) as cap:
                c3 = tetcand.render(state, cam).cpu().numpy()
            caps.append((cap.got, c3))
        if args.frames_out is not None:
            with SlotStats(tetcand.fast, torch) as stats:
                tetcand.render(state, cam)
            st = stats.frame(int(cam["height"]), int(cam["width"]))
            path = Path(args.frames_out) / f"{name}-{layout}-{pose}.npz"
            np.savez_compressed(path, frame_a=a, frame_b=b, **st)
            out["frames"] = {"path": path.name, "bands_read": len(stats.parts), "tied_pixels": int(st["tie"].sum())}
        del state
        torch.cuda.empty_cache()
    out["accuracy"], out["repeat"] = [], []
    vlog = np.asarray(params["vertex_log_density"], np.float32)
    vsh = np.asarray(params["vertex_sh"], np.float32)
    for r, c, d in acc:
        cand = np.nonzero((c0 <= c) & (c <= c1) & (r0 <= r) & (r <= r1))[0]
        with torch.no_grad():
            ref32 = ref_segments(tetref, mesh.vertices, mesh.tets, cand, vlog, vsh, cam, r, c, torch.float32, dev,
                                 torch, spec.BACKGROUND)
            ref64 = ref_segments(tetref, mesh.vertices, mesh.tets, cand, vlog, vsh, cam, r, c, torch.float64, dev,
                                 torch, spec.BACKGROUND)
        slots = caps[0][0].get(r * W + c)
        rec = {"pixel": [r, c], "diff": d, "tetref": want[r, c].tolist(), "start2": a[r, c].tolist(),
               "start2_capture_run": caps[0][1][r, c].tolist(), "candidates": int(len(cand))}
        if slots is None or slots["g"] is None:
            rec["error"] = "no slots captured (the band was not served by the card?)"
        else:
            rec.update(diagnose_pixel(ref32, ref64, slot_composite(slots, spec.BACKGROUND), vlog, mesh.tets))
        out["accuracy"].append(rec)
        print(summary_line(name, layout, pose, rec), flush=True)
    for r, c, d in rep:
        p = r * W + c
        ga, gb = caps[0][0].get(p), caps[1][0].get(p)
        rec = {"pixel": [r, c], "diff": d, "values": [a[r, c].tolist(), b[r, c].tolist(), caps[0][1][r, c].tolist(),
                                                      caps[1][1][r, c].tolist()]}
        if ga is None or gb is None:
            rec["error"] = "no slots captured"
        else:
            rec.update(compare_runs(ga, gb))
        out["repeat"].append(rec)
        print(f"{name} {layout} pose {pose} repeat px {r},{c}: diff {d:.3g}, " +
              (rec.get("error") or f"n {rec['n']}, same multiset {rec['same_multiset']}, tied entries "
               f"{rec['tied_entries']}, slot order differs {rec['slot_order_differs']}"), flush=True)
    return out


def summary_line(name, layout, pose, rec) -> str:
    head = f"{name} {layout} pose {pose} px {rec['pixel'][0]},{rec['pixel'][1]}: diff {rec['diff']:.4f}"
    if "error" in rec:
        return f"{head}: {rec['error']}"
    v = rec["values"]
    head += (f", tetref {np.round(rec['tetref'], 4).tolist()} (dump {np.round(v['tetref_dump'], 4).tolist()}, f64 "
             f"{np.round(v['f64'], 4).tolist()}), start2 {np.round(rec['start2'], 4).tolist()} (emulated "
             f"{np.round(v['start2_emulated'], 4).tolist()}); {rec['ref_segments']} segments, {rec['start2_slots']} "
             f"slots, {rec['start2_unmatched_over']} unmatched slots over {DIVERGE}")
    k = rec["first_divergence"]
    if k is None:
        return head + "; no segment diverges"
    s = rec["segments"][k]
    s2 = s["start2"]
    f64 = s["f64"] or {}
    body = (f"; first divergence seg {k} tet {s['tet']} hmin {s['hmin']:.3g} len {s['length']:.3g} l_in/out "
            f"{s['l_in']:.3f}/{s['l_out']:.3f} tau {s['tau']:.4g} (f64 {f64.get('tau', float('nan')):.4g}) T_in "
            f"{s['trans']:.4g} plain {s['plain']}")
    if s2 is None:
        return head + body + "; start2 has no such hit"
    k2 = s2["kernel_at_start2_entry"]
    return head + body + (f"; start2 t {s2['t_ulps']:+d} ulps, tau {s2['tau']:.4g} (kernel arithmetic at its entry "
                          f"{k2['tau']:.4g}, l_in {k2['l_in']:.3f}), T_in {s2['trans']:.4g}")


def child(args) -> int:
    import torch
    import candidate
    import poses as poses_mod
    import refcommon
    import tetloop
    import tetmesh
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
    torch.cuda.set_per_process_memory_fraction(max(0.05, min(1.0, (args.cap_mib - card_start2.CONTEXT_MIB) / total)))
    tetcand = candidate.load(args.build)
    built = json.loads((Path(args.build) / "build.json").read_text()).get("candidate_sha256")
    report = {"build": str(args.build), "build_candidate_sha256": built,
              "start2_sha256": refcommon.tree_hash(CAMPAIGN / "reference" / "start2"),
              "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "seed": args.seed,
              "vertex_cull": args.vertex_cull, "targets": []}
    report["build_is_start2"] = built == report["start2_sha256"]
    scenes = {name: (m, o) for name, m, o in args.scene}
    for name in dict.fromkeys(t[0] for t in args.target):
        mesh = tetmesh.load(scenes[name][0])
        params, _ = tetloop.load_model(scenes[name][1])
        rng = np.random.default_rng(args.seed)
        drawn = poses_mod.draw(rng, mesh.vertices, mesh.tets, {"ring": args.ring, "near": args.near,
                                                               "frame": args.frame})
        scene = {"mesh": mesh, "params": params, "drawn": drawn}
        for tname, layout, pose in args.target:
            if tname == name:
                report["targets"].append(child_target(name, layout, pose, scene, tetcand, args, torch))
        del scene, mesh, params
    report["passed"] = report["build_is_start2"]
    Path(args.child_out).write_text(json.dumps(report, indent=1, default=_json))
    return 0


def _json(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return str(x)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--scene", type=card_start2.parse_scene, action="append", required=True)
    ap.add_argument("--target", type=parse_target, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap-mib", type=float, default=card_start2.CAP_MIB)
    ap.add_argument("--vertex-cull", type=float, default=0.0)
    ap.add_argument("--pixels", type=int, default=4)
    ap.add_argument("--floor", type=float, default=0.01)
    ap.add_argument("--repeat-pixels", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ring", type=int, default=4)
    ap.add_argument("--near", type=int, default=4)
    ap.add_argument("--frame", type=int, default=2)
    ap.add_argument("--ref-pair-budget", type=int, default=card_start2.REF_PAIR_BUDGET)
    ap.add_argument("--frames-out", type=Path)
    ap.add_argument("--child-out", type=Path, help=argparse.SUPPRESS)
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--compare"]:
        if len(argv) != 3 or not all(Path(d).is_dir() for d in argv[1:]):
            print("dump_start2: --compare OLD_DIR NEW_DIR", file=sys.stderr)
            return 2
        recs = compare_frames(Path(argv[1]), Path(argv[2]))
        for r in recs:
            print(json.dumps(r), flush=True)
        return 0 if recs else 2
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    if not 0 < args.cap_mib <= 8000:
        print("dump_start2: --cap-mib must be in (0, 8000], the card's guard", file=sys.stderr)
        return 2
    if args.out.exists():
        print(f"dump_start2: {args.out} exists", file=sys.stderr)
        return 2
    names = {s[0] for s in args.scene}
    missing = sorted({t[0] for t in args.target} - names)
    if missing or not (math.isfinite(args.vertex_cull) and args.vertex_cull >= 0):
        print(f"dump_start2: targets name no --scene ({missing}) or a bad --vertex-cull", file=sys.stderr)
        return 2
    if args.child_out is not None:
        return child(args)
    if args.frames_out is not None:
        if args.frames_out.exists() and any(args.frames_out.iterdir()):
            print(f"dump_start2: {args.frames_out} is not empty", file=sys.stderr)
            return 2
        args.frames_out.mkdir(parents=True, exist_ok=True)
    return card_start2.parent(args, argv, script=__file__, label="dump_start2")


if __name__ == "__main__":
    sys.exit(main())
