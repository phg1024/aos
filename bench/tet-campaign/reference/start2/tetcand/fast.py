"""The fast candidate stage: one CUDA kernel per band of pixel rows, in place of the PyTorch candidate
builder and plane intersection.

The extension (csrc/tetcand_fast) does for one band in one geometry walk what band_pairs and segments
used to take two passes and three more stages to do: every (pixel, tet) pair whose pixel centre lies in
the tet's screen box, tested against the tet's four face planes, and each hit written straight into the
pixel-major workspace the composite kernel reads - at the slot its own pixel's counter hands out, so no
counting pass, no compaction, no histogram, no scatter. It keeps each band's overflow word on the card,
so a frame reads back a few bytes for the whole frame instead of synchronising inside every band, which
is what the PyTorch path's candidate builder and hit mask do.

This module owns the workspaces (allocated once, when the mesh is loaded, and reused by every frame),
launches the bands and composites them. It changes nothing a frame means: without the extension, or on a
band the card cannot serve, the caller renders that band with the PyTorch path, unchanged.
"""

from __future__ import annotations

import torch

try:
    from tetcand_fast import band as _band
except Exception:
    _band = None

try:
    from tetcand_fast import composite as _composite
except Exception:
    _composite = None

# The vertex layout's walk and composite (the reference's per-vertex log density and per-vertex colour): the
# same module, two more entry points, so a build without them still serves the per-tet layout.
try:
    from tetcand_fast import band_vertex as _band_vertex
    from tetcand_fast import composite_vertex as _composite_vertex
except Exception:
    _band_vertex = None
    _composite_vertex = None

# The slots one band's pixel-major workspace holds: pixels x kCompCap, kCompCap the stride each pixel's
# part has (and the longest run the composite kernel holds, in common.cuh). A lego band of 64 rows at 400
# columns is 25,600 pixels, 52.4 million slots, 629 MB of int32+float32+float32 - and the arrays this
# replaced, the compacted pair list the walk used to build before the compositing scattered it again,
# were 40 million pairs x 24 bytes = 960 MB, so the frame's peak went down. A band wider than the
# workspace gets a bigger one, once (ensure below); a frame is never wrong, only slower.
WCAP = 25_600 * 2048

# The stride each pixel's part of the workspace has, which is the longest run composite_kernel holds:
# the same constant common.cuh gives the kernels, kept here only to size the arrays.
STRIDE = 2048

# The fused compositing (fuse_bands below) is on: the walk that scatters as it goes plus the card's
# front-to-back walk, after the two faults in composite_kernel were fixed (the diagnostic bucket bound,
# and the colour not being reduced across the block), every view of renderqual --quick sits above 68 dB
# against the reference renderer. Setting this False returns the frame to the PyTorch compositing of
# round 5, which the fallback in vectorized.render still implements exactly.
USE_FUSED = True


def for_mesh(mesh: dict, wcap: int = WCAP, vertex: bool = False):
    """The workspaces, sized once for this mesh, or None when there is no card or no extension. The
    padded normals are derived from the mesh's own in load; they are never part of the artifact.

    vertex: the model is the reference's per-vertex layout, so the frames take band_vertex and
    composite_vertex, and each buffer also holds o_g, three floats per slot - the segment's own colour,
    (A - B) c_in + B c_out, which the vertex walk leaves for the composite; o_len then holds the
    segment's optical depth instead of its length, and o_tet the tet, as on the per-tet layout (the
    composite's tie order between equal entries). None when the extension has no
    vertex entry points: the frames are then vertex_band's."""
    if _band is None or _composite is None or mesh["normals"].device.type != "cuda":
        return None
    if vertex and (_band_vertex is None or _composite_vertex is None):
        return None
    tets = int(mesh["normals"].shape[0])
    normals = mesh["normals"]
    dev = normals.device
    out = {
        "normals4": torch.cat((normals, normals.new_zeros(tets, 4, 1)), dim=-1).contiguous(),
        "offsets": mesh["offsets"].contiguous(),
        "tets4": mesh["tets"].to(torch.int32).contiguous(),
        "wcap": int(wcap),
        "ocap": 0,
        # The pixel-major workspace twice over (round 10): each entry holds a set of (counts, o_tet,
        # o_t, o_len), so band k can be composited out of one set while band k+1 is walked into the
        # other. The keys counts/o_tet/o_t/o_len stay as aliases of buffer 0.
        "buffers": [(None, None, None, None), (None, None, None, None)],
        "counts": None,
        "o_tet": None,
        "o_t": None,
        "o_len": None,
        # One overflow word per band, as before: the walk that writes band k's word and the composite
        # that reads it are ordered by an event between the streams, and the frame's one readback
        # happens after the current stream has waited on the last composite events, so the two streams
        # never race on a word and no second slice is needed.
        "covf": torch.zeros(64, dtype=torch.int32, device=dev),
        # The pipelining's card objects, made once on the first frame that can use them (pipeline
        # below) and reused by every frame: the side stream, its raw handle, and two events per buffer
        # - the walk's and the composite's.
        "side": None,
        "handle": 0,
        "ev_w": None,
        "ev_c": None,
        "ev0": None,
        # The vertex layout (vertex above): the faces' heights over their opposite vertices, for the
        # barycentrics at a hit's two ends, and per buffer the segments' colours [slots * 3].
        "vertex": bool(vertex),
        "heights": mesh["heights"].float().contiguous() if vertex else None,
        "gbuf": [None, None],
    }
    ensure(out, WCAP // STRIDE)
    return out


def pipeline(state: dict):
    """The frame's second stream and its events, made once for the mesh and reused by every frame
    (creating them per frame costs more than the overlap buys). Returns (side stream, its raw handle,
    the two walk events, the two composite events), or None when the card will not do it."""
    if state["side"] is not None:
        return state["side"], state["handle"], state["ev_w"], state["ev_c"], state["ev0"]
    try:
        side = torch.cuda.Stream()
        state["side"] = side
        state["handle"] = int(side.cuda_stream)
        state["ev_w"] = [torch.cuda.Event(), torch.cuda.Event()]
        state["ev_c"] = [torch.cuda.Event(), torch.cuda.Event()]
        state["ev0"] = torch.cuda.Event()
    except Exception:
        state["side"] = None
        state["handle"] = 0
        return None
    return state["side"], state["handle"], state["ev_w"], state["ev_c"], state["ev0"]


def ensure(state: dict, pixels: int) -> None:
    """The pixel-major workspace and the per-pixel counters, grown once to the widest band the frames
    ask for: pixels slots of stride STRIDE each, and one counter per pixel. BOTH buffers grow together
    (round 10), so the pipelining never finds the next band's workspace smaller than this one's. The
    size is the widest band any frame asked for, never per frame, so the doubling stays bounded.
    """
    if state["counts"] is not None and state["counts"].numel() >= pixels:
        return
    slots = max(int(pixels) * STRIDE, state["wcap"])
    dev = state["covf"].device
    vertex = bool(state.get("vertex"))
    for i in range(len(state["buffers"])):
        # Both layouts write the tet per slot: the composite breaks ties between equal entries by it, so a
        # pixel is the same on every run (the vertex layout's o_g, its colours, comes on top: 24 B a slot).
        state["buffers"][i] = (torch.empty(slots // STRIDE, dtype=torch.int32, device=dev),
                               torch.empty(slots, dtype=torch.int32, device=dev),
                               torch.empty(slots, dtype=torch.float32, device=dev),
                               torch.empty(slots, dtype=torch.float32, device=dev))
    state["counts"], state["o_tet"], state["o_t"], state["o_len"] = state["buffers"][0]
    if vertex:
        # Freed before the new ones are taken, so a growth never holds both generations at once.
        state["gbuf"] = [None, None]
        state["gbuf"] = [torch.empty(slots * 3, dtype=torch.float32, device=dev) for _ in range(2)]
    state["ocap"] = slots


def rays(dirs: torch.Tensor) -> torch.Tensor:
    """The rays as [H * W, 4] float32, the fourth component unused, so the kernel reads one float4."""
    return torch.cat((dirs, dirs.new_zeros(dirs.shape[0], 1)), dim=-1).contiguous()


def project(mesh: dict, w2c: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Every mesh vertex as a projected pixel, [V, 4] float32 (u, v, then two unused), for the kernel to
    walk each tet's projected footprint instead of its box.

    The float64 arithmetic is screen_boxes' own, term for term, so the kernel's hull agrees with the
    boxes it clamps to; the result is a float32 copy, which the kernel widens its span for. Recomputed
    for every frame: nothing here depends on the camera across frames."""
    v = mesh["vertices"].to(torch.float64)
    cam = v @ w2c[:3, :3].T + w2c[:3, 3]
    u = cam[:, 0] / cam[:, 2] * K[0, 0] + K[0, 2]
    w = cam[:, 1] / cam[:, 2] * K[1, 1] + K[1, 2]
    return torch.stack((u, w, torch.zeros_like(u), torch.zeros_like(u)), dim=-1).float().contiguous()


def fuse_bands(state: dict, dirs_all: torch.Tensor, origin: torch.Tensor, boxes, verts: torch.Tensor,
               rows, width: int, sigma, rgb, background: float, vertex=None):
    """Walks every band of the frame and composites it, on the card, and returns (image, flags):
    image is the frame's [sum rows * width, 3] pixels and flags[k] says band k must still be rendered
    the PyTorch way - a pixel whose run is longer than the composite kernel holds. The frame's image
    starts as the background everywhere, which is what a pixel with no segments gets from the PyTorch
    path's background term, so only the pixels the card has work for are written.

    The bands are pipelined (round 10): the workspace exists twice over, so band k's composite runs on
    a side stream out of buffer k%2 while band k+1's walk runs on the frame's stream into the other
    buffer. The walk is bound by global memory and atomics and ends on a long-tet tail; the composite
    is bound by shared memory and exp; run back to back they idle each other, and now they do not.
    Two events per buffer carry the only cross-stream dependencies - the walk's, which the side stream
    waits on before compositing that band, and the composite's, which the frame's stream waits on
    before the walk that reuses that buffer two bands later - and one event at the top lets the side
    stream see the frame's inputs. Different bands write disjoint image rows and disjoint buffers, so
    nothing else crosses. Still exactly one synchronisation per frame: the readback of the overflow
    words at the end, after the current stream has waited on the last composite events. The hit set and
    the composite arithmetic are untouched - only when the kernels run changed.

    vertex = (vertex_log_density [V] float32, vertex colours [V, 4] float32) renders the reference's
    per-vertex layout (sigma and rgb are then unused): the same bands, buffers, streams and events, with
    band_vertex and composite_vertex in place of band and composite (see for_mesh)."""
    if _band is None or _composite is None:
        raise RuntimeError("no candidate extension")
    if vertex is not None and not (state.get("vertex") and _band_vertex is not None
                                   and _composite_vertex is not None):
        raise RuntimeError("the workspaces were not made for the vertex layout")
    pixels = sum(row1 - row0 for row0, row1 in rows) * width
    image = torch.full((pixels, 3), float(background), dtype=torch.float32, device=state["covf"].device)
    ensure(state, max((row1 - row0) * width for row0, row1 in rows))
    if state["covf"].numel() < len(rows):
        state["covf"] = torch.zeros(len(rows), dtype=torch.int32, device=image.device)
    covf = state["covf"][:len(rows)]
    covf.zero_()
    c0, c1, r0, r1 = boxes
    bg = float(background)
    pipe = pipeline(state)
    if pipe is None:
        # No side stream (or it could not be made): the frame is the sequential one it was - band
        # walked, band composited, next band walked, all on the frame's stream and all out of buffer 0.
        for k, (row0, row1) in enumerate(rows):
            _walk(state, 0, dirs_all, origin, c0, c1, r0, r1, verts, row0, row1, width, covf[k:k + 1], vertex, 0)
            _comp(state, 0, sigma, rgb, image[row0 * width:row1 * width], covf[k:k + 1], bg, vertex, 0)
        got = covf.to("cpu")
        return image, [bool(int(got[k])) for k in range(len(rows))]

    side, handle, ev_w, ev_c, ev0 = pipe
    try:
        _pipeline(state, side, handle, ev_w, ev_c, ev0, dirs_all, origin, c0, c1, r0, r1, verts, rows, width,
                  sigma, rgb, image, covf, bg, vertex)
    except Exception:
        # A launch failed part way through the frame. The side stream may still hold composites that
        # write this frame's image, and the caller now renders the whole frame the PyTorch way, whose
        # allocations could be handed the memory this image is freed into - so drain the side stream
        # before the frame falls back. Only the error path pays for it.
        side.synchronize()
        raise
    # The frame's one readback: the current stream waits for the composites still running on the side
    # stream (the last two bands), then the overflow words come over once, as they always did. The
    # host sync this copy implies therefore also orders every side-stream write.
    cur = torch.cuda.current_stream()
    cur.wait_event(ev_c[0])
    cur.wait_event(ev_c[1])
    got = covf.to("cpu")
    return image, [bool(int(got[k])) for k in range(len(rows))]


def _walk(state, i, dirs_all, origin, c0, c1, r0, r1, verts, row0, row1, width, ovf, vertex, handle):
    """Band row0..row1's walk into buffer i: the per-tet layout's band, or with vertex band_vertex."""
    counts, o_tet, o_t, o_len = state["buffers"][i]
    if vertex is None:
        _band(state["normals4"], state["offsets"], dirs_all, origin, c0, c1, r0, r1, verts, state["tets4"],
              row0, row1, width, counts, o_tet, o_t, o_len, ovf, handle)
    else:
        vlog, vrgb = vertex
        _band_vertex(state["normals4"], state["offsets"], state["heights"], dirs_all, origin, c0, c1, r0, r1, verts,
                     state["tets4"], vlog, vrgb, row0, row1, width, counts, o_tet, o_t, o_len, state["gbuf"][i], ovf,
                     handle)


def _comp(state, i, sigma, rgb, out, ovf, background, vertex, handle):
    """Buffer i's composite into out: the per-tet layout's, or with vertex composite_vertex."""
    counts, o_tet, o_t, o_len = state["buffers"][i]
    if vertex is None:
        _composite(sigma, rgb, out, counts, o_tet, o_t, o_len, ovf, background, handle)
    else:
        _composite_vertex(out, counts, o_tet, o_t, o_len, state["gbuf"][i], ovf, background, handle)


def _pipeline(state, side, handle, ev_w, ev_c, ev0, dirs_all, origin, c0, c1, r0, r1, verts, rows, width, sigma,
              rgb, image, covf, background, vertex=None):
    """The pipelined frame itself: band k's composite on the side stream out of buffer k%2 while band
    k+1 is walked on the frame's stream into the other buffer (see fuse_bands)."""
    # Everything the kernels read - the rays, the boxes, the projection, sigma, rgb and the background-
    # filled image - was made on the frame's stream, so the side stream must first wait for what that
    # stream has already been given. One event, recorded once per frame on a cached Event object.
    cur = torch.cuda.current_stream()
    ev0.record(cur)
    side.wait_event(ev0)
    for k, (row0, row1) in enumerate(rows):
        i = k % 2
        if k >= 2:
            # Buffer i holds band k-2's hits until that band's composite is done: the only dependency
            # between the two streams, since bands share neither image rows nor workspace.
            cur.wait_event(ev_c[i])
        _walk(state, i, dirs_all, origin, c0, c1, r0, r1, verts, row0, row1, width, covf[k:k + 1], vertex, 0)
        ev_w[i].record(cur)
        side.wait_event(ev_w[i])
        _comp(state, i, sigma, rgb, image[row0 * width:row1 * width], covf[k:k + 1], background, vertex, handle)
        ev_c[i].record(side)
