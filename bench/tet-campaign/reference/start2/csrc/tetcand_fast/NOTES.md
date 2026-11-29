# tetcand_fast

One CUDA extension module, candidates.cu + composite.cu, sharing common.cuh, that does a whole band of
pixel rows in one geometry walk and then composites it, on the card.

The band's one walk (candidates.cu)
-----------------------------------

walk_kernel: the block's 256 threads are eight warps and eight tets, warp w walking tet
`blockIdx.x * 8 + w`, and every hit the walk finds is written straight into the pixel-major workspace
the compositing reads:

    slot = pixel * kCompCap + atomicAdd(&counts[pixel], 1)

`counts` is cleared for the band's pixels before the walk (a cudaMemsetAsync in `band`), so its final
value is that pixel's run length and the compositing needs no histogram and no prefix sum of one - a
pixel's part of the workspace starts at its own index times the stride. A hit whose counter reaches
`kCompCap` (2048, in common.cuh) belongs to a pixel whose run is longer than composite_kernel's shared
memory: it is not written, the band's overflow word is set, and the band is rendered by the PyTorch
path, which writes those rows itself. Because the stride and the sort capacity are the same constant in
the same header, "the run does not fit" is one condition and a hit can never spill into the next
pixel's part.

What this replaced, and why it is faster: the walk used to run twice per band - counts_kernel walking
every tet's hull span and testing the four face planes to count hits, then write_kernel repeating the
identical walk to write them compacted in tet order - and the compositing read those pairs back to
histogram them by pixel (hist_kernel), prefix-sum the histogram (scan_kernel) and scatter the pairs into
this same pixel-major workspace (scatter_kernel). Five passes over the tets and one full pair list per
band, where four of the passes ask the same question of the same rays. Now the walk answers it once and
scatters as it goes; the per-pixel atomic counter is also what makes the compaction unnecessary, since
the order a pixel's hits arrive in no longer matters - composite_kernel sorts each run by entry first
thing. The ballots and the running exclusive scan the compacted walk needed to place a hit among its
tet's pairs are gone with it, so the lanes never wait on one another inside a row.

The arithmetic is the PyTorch path's, in the same order and the same float32:
  nd = n . d and room = b - n . o for the tet's four faces; the entry is the largest of room / nd over
  the faces with nd < 0 clamped at 0, the exit the smallest over nd > 0, a face with nd == 0 outside
  when room < 0, a hit when the exit is past the clamped entry. room does not depend on the ray's
  direction, so a tet's four rooms are computed once and its normals stay in registers while its box is
  walked. The dots and the room use the _rn intrinsics so their rounding is the PyTorch path's; the
  division is __fdividef, because the correctly rounded one costs more than the rest of the band
  together and a pair it moves by two bits is a grazing one, whose segment is a few millionths long and
  is weighted by that.

The rows walked are still the tet's screen box's (r0..r1, clamped to the band), from screen_boxes' own
int64 arrays. The columns are the tet's projected convex hull at that row when the frame's projected
vertices are at hand, and the box's columns when they are not (fast.project hands the kernel one
contiguous [V, 4] float32 tensor, projected once per frame with screen_boxes' own float64 arithmetic;
the kernel gathers the tet's four vertices from the mesh's own tets into a Hull - four (u, v) pairs and
the differences of the six segments joining them - and for each row asks where the row's centre line
v = r + 0.5 crosses those six segments: a segment whose ends lie strictly on either side crosses at
u = u_i + (vc - v_i) * du / dv, an end lying on the line is itself a crossing, a segment running along
it gives both its ends; the smallest and largest crossing are the hull's ends at that row). The span
becomes columns with the box's own rule, lo = ceil(u_min - 0.5), hi = floor(u_max - 0.5), clamped to
c0..c1, and the same segment() plane test runs on each of them, unchanged.

Nothing is approximated. The vertices are float32 copies of a float64 projection and the interpolation
adds a few ulps, so the span is widened by a pad (2e-3 + 2e-6 of the coordinates' magnitude, the same
slack the crossing tests use) before the ceil/floor; a near-parallel segment or one crossing near an end
contributes both its ends instead of an ill-conditioned interpolation. The pad can only add a column the
plane test then rejects, never drop a column whose ray enters the tet, so the hit set is the box walk's
apart from pixels sitting on the hull boundary, which the plane test accepts or rejects by rounding.

The warp mapping is kept from round 8: lane L takes the columns lo+L, lo+L+32, ... of each row's span,
so the 32 rays a warp reads are 32 contiguous float4s, 512 contiguous bytes, one fully coalesced load,
and the per-tet serial loop is 32 times shorter. row0..row1, width and the row's span are uniform across
the warp, so every lane takes the same branches.

The compositing of the band, on the card (composite.cu)
-------------------------------------------------------

composite.cu is bound as tetcand_fast.composite and takes the band's workspace - counts and the three
arrays - and puts the band's image rows there, in place of the PyTorch composite's int64 key sort,
global float64 running sum, exp/expm1 and two index_adds:

composite_kernel, templated on CAP in {64,128,256,512,1024,2048}: one block per pixel per bucket,
taking the runs of (CAP/2, CAP] and exiting at once otherwise, so a pixel pays for the shared memory
and sort stages its own run needs. It gathers its run from `p * kCompCap`, sorts it by entry with
Batcher's bitonic network over CAP slots (absent slots keyed +infinity), and composites it with all 128
threads as a scan rather than a loop: with tau_i = sigma[tet_i] * length_i and S the running sum,
weight_i = exp(-S_{i-1}) - exp(-S_i), so color = sum_i (E_{i-1} - E_i) rgb[tet_i] with one expf per
segment and no serial dependency; a segment entering below 1e-4 is masked, and the background sees the
deepest S among the segments that stayed. A float64 model of this exact pipeline (numpy, one lego band)
matches the PyTorch composite to 0.0 - the arithmetic is right.

hist_kernel, the compositing's scan_kernel and scatter_kernel are gone with the pair list they read:
the walk already left the segments pixel-major and already counted them. The background is no longer
written by a kernel either: vectorized.render fills the frame's image with the background before the
bands run, which is exactly what the old scan_kernel did for the pixels no bucket touches (a pixel with
no segments keeps background * exp(-0) = 1), and a band the card cannot serve has its rows overwritten
by the PyTorch path.

Two faults composite_kernel had in round 6, both still fixed and untouched by this round: the bucket
bound must be `PREV = CAP == 64 ? 0 : CAP / 2` (a diagnostic bound let CAP=1024 take runs its lower
buckets already served), and the colour must be reduced across the whole block, not just the warp
(`sred[kCompBlock / 32][4]`, thread 0 summing the colours and maxing the depths) - the scan walk spreads
a run over all four warps, so a warp-only sum made long runs come out dark.

Host side: tetcand/fast.py and tetcand/vectorized.py
----------------------------------------------------

fast.py owns the workspaces (for_mesh, grown on demand by ensure) and exposes one call,
fuse_bands, which for the frame fills the image with the background, then per band launches band() and
composite() back to back on the frame's one stream - the bands share the pixel-major workspace, so a
band is composited before the next one is walked - and reads the bands' overflow words back once, at
the end, for the whole frame. vectorized.render calls it, uses the image for every band the card served
and renders a flagged band with the PyTorch path (band_pairs + segments + composite), unchanged, into
the same rows.

The arrays: o_tet (int32), o_t and o_len (float32), pixels * kCompCap slots - 25,600 pixels at 400
columns and 64 rows is 629 MB - and counts, one int per pixel. The pair list this replaced was 40 million
pairs x 24 bytes = 960 MB, so the frame's peak went down as well as its time: measured on lego at 400 x
400, peak 1163 MiB against 2218 MiB and reserved 1450 against 5642.

Fallbacks, in tetcand/vectorized.py render():
- the extension is missing or the device is not CUDA: fast.for_mesh returns None and every band takes
  the PyTorch path (band_pairs + segments), unchanged;
- the color layout is not the plain per-tet SH (corner or vertex), or stop_below is set: the kernel is
  skipped;
- any error launching: the frame falls back whole;
- a pixel whose run is longer than kCompCap: the walk sets the band's word and does not write that hit,
  composite_kernel returns for every pixel of the band, and the PyTorch path writes all its rows - so
  what the walk did or did not write for a flagged band never reaches the image. Verified by forcing
  bands 1 and 3 of a lego frame to overflow with their walks skipped: those two bands matched a
  pure-PyTorch frame to 1.4e-6 while the card-served bands kept their usual 1e-4;
- a frame whose projected vertices cannot be produced: render() hands the kernel an empty tensor, band()
  passes a null pointer, and the walk is the box walk it was before - the frame is only slower, never
  wrong.

Measured on lego at 400 x 400, the same poses through both builds of the candidate:

| poses        | this round | round 8 |
|--------------|-----------:|--------:|
| ring (4)     | 25-26 ms   | 90-95 ms |
| near (6)     | 24-36 ms   | 86-206 ms |
| frame (4)    | 22-26 ms   | 69-95 ms |

(the ring median over 24 fresh ring poses 26.1 ms against 94.9 ms, the reference renderer 2.42 s).
Near poses gained most: a lego band of a near camera reaches 9.4 million hits, over the 4 million pair
workspace the old build fell back on, so those bands used to be rendered by PyTorch and now go through
the card. renderqual --quick with the fused path on: 73.6 dB ring (worst 73.2), 65.2 dB near, 73.2 dB
frame - mean 71.4, worst 65.2, the same as round 8 within the compositing's own noise. The images of
both builds on ten ring/near/frame poses agree at 95-112 dB, which is the run-to-run noise of the
float32 walk: the hit sets are the same.

Pipelining the bands (round 10)
-------------------------------

Run back to back the two kernels idle each other: walk_kernel is bound by global memory and the
per-pixel atomics and ends on the long-tet tail (one warp still walking the last fat tet while the
other 255 threads have retired), and composite_kernel is bound by shared memory and expf. They want
very different parts of the card, so one frame now overlaps them.

What makes that possible is that the pixel-major workspace exists twice over. `fast.for_mesh` keeps
`state["buffers"] = [(counts, o_tet, o_t, o_len), (...)]`, band k is walked into buffer k%2 and
composited out of the same one, and `ensure` grows both sets together to the widest band any frame has
asked for - never per frame, so the doubling is bounded: 629 MB more at 400 x 400, peak 1765 MiB and
reserved 2048 MiB on lego against 1163/1450 before (the cap is 8000). `band` and `composite` each take
one more argument, `stream_handle`: a `cudaStream_t` the caller hands over as an int64, 0 (the pybind
default) meaning the calling thread's current stream, exactly as before. The memset of the band's
counters rides on the same stream as the walk that uses them, so it can never clear a band the other
stream has already started.

`fast.pipeline` makes the side `torch.cuda.Stream` and its events once per mesh, never per frame (the
handshake of creating them costs more than the overlap buys), and `fast.fuse_bands` drives the frame:
one cached event at the top, recorded on the frame's stream, which the side stream waits on so it can
see the rays, the boxes, the projection, sigma, rgb and the background-filled image; then per band a
`ev_w[k%2]` recorded after the walk, which the side stream waits on before compositing that band, and a
`ev_c[k%2]` recorded after the composite, which the frame's stream waits on before the walk two bands
later that reuses that buffer. Those are the only cross-stream dependencies: different bands own
disjoint image rows and disjoint buffers. The overflow words are still one per band and still copied
back once, at the end, after the frame's stream has waited on both composite events - so the frame's
single synchronisation is unchanged, and the host sync it implies also orders every side-stream write
(renderchild synchronises the card before it stops the clock, so the overlap is inside the measured
time). If a launch throws part way through, `fuse_bands` synchronises the side stream before re-raising:
the fallback renders the frame the PyTorch way, and its allocations must not be handed memory that a
composite still in flight is writing.

What did NOT change: the walk's geometry, the hull and box spans, the plane arithmetic, `kCompCap`, the
composite kernel's sort and scan, the bucket sizes, the chunking and every PyTorch fallback. Only when
the kernels run. The images say so - the same build with `fast.pipeline` made to return None (which
takes the sequential loop that is still there) differs from the pipelined one by 6e-8 at most, about
200 dB, which is the bitonic sort meeting equal keys in a different order.

Measured on lego at 400 x 400, same build, same poses, one run each (median of 24, card synchronised
per frame): ring 23.4 ms pipelined against 26.1 sequential, near 23.9 against 26.6 - about 10%. The
frame is not halved: the two halves of the pipeline are close in cost, so the win is bounded by the
longer of walk and composite rather than by their sum, and the readback at the end is still there. The
next round should look at the tail of walk_kernel itself (the fat tets that outlive their block) and at
the composite's shared-memory buckets, not at scheduling again.

The per-vertex layout (the freeze port, decision 25)
----------------------------------------------------

The reference is now a log density per vertex, linear inside each tet, and degree-1 SH per vertex,
interpolated (tetref/spec.py's "vertex" density and colour). start2 renders it on the card with two more
entry points in the same module, `band_vertex` and `composite_vertex`, and keeps the per-tet ones,
untouched, for a model baked per tet. `fast.for_mesh(mesh, vertex=True)` makes the workspaces for it, and
`vectorized.render` sends a vertex density to `render_vertex`, which drives `fast.fuse_bands(...,
vertex=(log densities, vertex colours))` and renders any band the card flags (or a whole frame it cannot
run) with `vertex_band`. `vertex_band` is tetref's render_vertex band, line for line.

What the walk does differently (candidates.cu, `tet_walk<true>`): the rows, the hull spans, the plane test
and the slot each hit takes are the per-tet walk's. Per tet it also loads a `Corners` once: the
reciprocals of the four faces' heights, the four corners' log densities clamped to
[-30, 30], and the corners' RGB at this frame's view directions (`vectorized.vertex_rgb`, computed per
frame from the vertex SH, [V, 4] so a corner is one float4). `segment<true>` also leaves the four n . d.
Then per hit, `vertex_hit` finds the barycentrics at the entry and the exit, (room_i - t nd_i) / h_i, and
from them:
  - tau = length exp(l_in) phi(l_out - l_in), where l is the interpolated log density, clamped again
    (segment_tau), and phi(q) = expm1(q) / q with its series under 1e-4;
  - g = (A - B) c_in + B c_out, A = 1 - exp(-tau) and B = A / tau - exp(-tau) (series under 1e-2), with
    c_in and c_out the corners' colours weighted by colour_weights at each end (the reference's guarded
    weights, NaN and non-barycentric rows included).
The hit writes the entry to o_t, tau to o_len and g to o_g (three floats per slot). It writes no tet:
everything about a segment except its transmittance is its own, so it is computed once, by the warp
that already holds the tet in registers. The composite never gathers mesh data.

The composite (composite.cu, `composite_kernel<CAP, true>`) is the per-tet kernel with three changes. The
sort carries each segment's position in its run in place of its tet (and breaks exact entry ties by tau, then
g, below). The scan sums o_len directly. A
segment adds T_in g, with T_in = exp(-S_{i-1}), the same transmittance the per-tet path weights by
(there, E_{i-1} - E_i = T_in A times a constant colour). The 1e-4 stop, the background and the buckets
are unchanged, and so is the shared memory: g stays in global memory and is read through the sorted
position.

The arithmetic is float32. tetref does tau and the scan in float64, and start2's float32 tau is about
1e-6 relative to that, far below the composite's own float32 scan and its stop. tests/test_start2.py has a
float32 numpy model of exactly this pipeline (vertex_hit and the composite's scan and stop) on tetref's
own hits, matching tetref's render_vertex to 2e-5.

The cull (tetcand/__init__.py): a tet is dropped when exp(the largest clamped corner log density) x its
longest edge is under CULL_TAU_VERTEX, which is 0 - no cull (the card sweep below). The interpolated log
density never exceeds its largest corner, so this bounds tau exactly as softplus(density) x longest edge
does per tet. The per-vertex parameters stay whole, and the compacted tets still index them.

Memory: each buffer gains o_g, 12 bytes a slot, and drops o_tet (a one-int placeholder on this layout), so
a slot is 20 bytes against 12. At 400 x 400 with 64-row bands that is 1.05 GB a buffer, about 2.1 GB for the
pair, against 1.26 GB for the per-tet layout's.
tests/card_start2.py measures the peak under an NVML cap.

The first card test (S6, edc3e51, 2026-11-28; tests/card_start2.py on the four reference meshes of 3.1M-6.0M
tets, 10 poses each, against tetref): no band flagged, NVML peak 5368 MiB, 3.3-4.9x tetref's frame time on the
vertex rows. Ficus passed every row; lego and ship missed renderdiff's max_abs 0.04 on a handful of pixels
(bad_fraction about 3e-5; up to 0.2 on ship) on every vertex row and never on the per-tet bake; and four rows of
both layouts repeated only to 3-7e-6, over the 1e-6 bar. tests/dump_start2.py read the card's own slots back
for the worst pixels and listed them against tetref's segments: every slot matched (entries within 5 ulps, no
segment's contribution off by more than 1.4e-4), and those slots composited sequentially gave tetref's pixel
exactly. The walk was right; the composite was not. Two causes, and the two changes:
  - The scan. A thread's chunk started after incl - part, its lane's inclusive sum less its own part. The
    vertex fits put segments of tau 1e6-1e8 into a run (an exp(30) corner over a long chord), and a float32 ulp
    at 1e8 is 8, so when a thread's part held one of those, the depth in front of it - a few units - came out
    as 0 or 8, and the chunk's segments ahead of the opaque one were weighted by e^(+-several). The chunk now
    starts after the lane below's inclusive sum, taken as it is (__shfl_up_sync), which adds and never
    subtracts. The per-tet bake's densities are means of the corners' logs, so it rarely has such taus.
  - The tie order. The sort keyed on the entry alone, and a pixel's slots come in the order the walk's atomics
    hand them out, so exactly tied entries (a ray through an edge or a vertex) were summed in a run-dependent
    order: the dump found one or two tied entries, in a different slot order between two runs, at every pixel
    that repeated differently. The per-tet kernel now sorts by (entry, tet), a total order and the
    reference's own tie order; the vertex kernel, which has no tet per slot, by (entry, tau, g), g read from
    the workspace only on an exact tie - slots equal in all five are interchangeable. Either way a frame is the
    same on every run. (A first version wrote the tet per vertex slot and carried a fourth array through the
    sort: repeats 0, but the vertex frames about 10% slower and 0.4 GB more; on the per-tet layout the tie key
    cost nothing.)
The walk itself is unchanged (the fast division stays: its entries' couple of ulps showed nowhere near the
tolerance).
The cull sweep (1e-3, 1e-4, 1e-5, 0) kept 99.3-99.7% of the tets at 1e-3 and saved 2-3% of the frame time
over no cull, and no threshold fixed a miss, so CULL_TAU_VERTEX is 0.
