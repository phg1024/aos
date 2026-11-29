// One band of pixel rows at a time: every (pixel, tet) pair whose pixel centre lies inside the tet's
// screen box, intersected with the tet's four outward face planes, and each hit written straight into
// the pixel-major workspace the composite kernel reads - one geometry walk per band.
//
// The arithmetic is the PyTorch path's, in the same order and the same float32:
//   nd = n . d and room = b - n . o for the tet's four faces;
//   the entry is the largest of room / nd over the faces with nd < 0, clamped at 0, and the exit the
//   smallest of room / nd over the faces with nd > 0; a face with nd == 0 bounds nothing and is
//   outside the tet when room < 0; the pair is a hit when the exit is past the clamped entry and no
//   such face is outside. room does not depend on the ray's direction, so a tet's four rooms are
//   computed once and its four normals stay in registers while its box is walked.
//
// Where a hit goes: the pixel's part of the workspace, at the slot its own counter hands out,
//
//     slot = pixel * kCompCap + atomicAdd(&counts[pixel], 1)
//
// counts is cleared for the band before the walk, so its final value is that pixel's run length and
// the composite kernel needs no separate histogram pass - and no prefix sum, because a pixel's part
// starts at its index times the stride. A counter reaching kCompCap means the pixel's run is longer
// than composite_kernel's shared memory: that is the band's overflow, the hit is not written and the
// band is rendered by the PyTorch path, which writes those rows itself.
//
// What this replaces: the walk used to run twice per band - once to count each tet's hits and once,
// with the identical walk, to write them compacted in tet order - and the compositing then read those
// pairs back to histogram them by pixel, prefix-sum the histogram and scatter the pairs into this same
// pixel-major workspace. The order a pixel's hits arrive in no longer matters, because the composite
// kernel sorts each pixel's run by entry anyway, so one walk that scatters as it goes does the whole
// job: the counts, the compaction, the histogram and the scatter are one pass over the tets.
//
// A warp walks a tet: the block's 256 threads are eight warps and eight tets, and lane L takes the
// columns lo+L, lo+L+32, ... of each row's span, so the warp's 32 ray reads are 32 contiguous float4s
// - 512 contiguous bytes, one fully coalesced load - and the serial loop a tet used to run alone is 32
// times shorter. Nothing here synchronises or reaches the host: the band's overflow word stays on the
// card and the caller reads the frame's words back once.

#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "common.cuh"

namespace {

constexpr int kBlock = 256;         // threads per block
constexpr int kTets = kBlock / 32;  // tets per block: one warp walks one tet

// The tet's four face normals and the four rooms b - n . o for this camera. normals is [T, 4, 4] and
// offsets [T, 4] float32, both float4-aligned (a normal's fourth component unused), so a face is one
// load and the eight values stay in registers while the tet's box is walked.
struct Planes {
    float nx[4], ny[4], nz[4], room[4];
};

__device__ __forceinline__ Planes planes_of(const int tet, const float *__restrict__ normals,
                                            const float *__restrict__ offsets, const float ox, const float oy,
                                            const float oz) {
    const float4 *n = reinterpret_cast<const float4 *>(normals) + (size_t)tet * 4;
    const float4 b = reinterpret_cast<const float4 *>(offsets)[tet];  // the tet's four offsets, one float4
    const float off[4] = {b.x, b.y, b.z, b.w};
    Planes p;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        const float4 v = n[f];
        p.nx[f] = v.x;
        p.ny[f] = v.y;
        p.nz[f] = v.z;
        // The rounding of the PyTorch path, which multiplies and adds in separate steps: the
        // _rn intrinsics, so no fused multiply-add changes the last bit. A face's offset and the
        // camera's centre are of the order of the scene, so one bit there moves the entry by a
        // millionth, which is a large part of the length of a grazing segment.
        const float dot = __fadd_rn(__fadd_rn(__fmul_rn(v.x, ox), __fmul_rn(v.y, oy)), __fmul_rn(v.z, oz));
        p.room[f] = __fsub_rn(off[f], dot);
    }
    return p;
}

// The entry and the length of one ray's segment through the tet; false when it misses. The same
// operations, in the same order, as the PyTorch path's plane intersection, including the entry being
// clamped at 0 before the pair is judged: a ray starting inside the tet enters at 0, and a segment of
// no length is no hit.
//
// With ND (the vertex layout's walk) the four n . d are also left in nd_out, for the barycentrics at the
// segment's two ends, and a pair the fast division finds within kNearHit of a hit has its entry and exit
// recomputed with the correctly rounded division (__fdiv_rn), the PyTorch path's own room / nd, and is judged on
// those: the barycentric (room - t n . d) / h cancels at the entry face, so in a sliver tet (h small) the fast
// division's couple of ulps of entry move it by ulp(t) / h - enough, at the reference's steep log densities, to
// change a segment's tau many times over and to flip colour_weights' slack branch (the S6 card test: lego and
// ship missed by up to 0.2 on a handful of pixels; the per-tet layout does not care where a segment starts). The
// per-tet walk takes ND = false and is exactly what it was.
constexpr float kNearHit = 1e-5f;  // segment<true>: the fast division's margin before the exact pass

template <bool ND>
__device__ __forceinline__ bool segment(const Planes &p, const float dx, const float dy, const float dz,
                                        float *t_in_out, float *len_out, float *nd_out) {
    float t_in = -INFINITY, t_out = INFINITY;
    bool outside = false;
#pragma unroll
    for (int f = 0; f < 4; ++f) {
        const float d = __fadd_rn(__fadd_rn(__fmul_rn(p.nx[f], dx), __fmul_rn(p.ny[f], dy)), __fmul_rn(p.nz[f], dz));
        if (ND) {
            nd_out[f] = d;
        }
        if (d == 0.0f) {
            if (p.room[f] < 0.0f) {
                outside = true;
            }
            continue;
        }
        // The fast reciprocal division: the exact one costs more than the whole rest of the band
        // together, and a pair it moves by a couple of bits is a grazing one, whose segment is a
        // few millionths long and whose colour the compositing stage weights by that much.
        const float ratio = __fdividef(p.room[f], d);
        if (d < 0.0f) {
            t_in = fmaxf(t_in, ratio);
        } else {
            t_out = fminf(t_out, ratio);
        }
    }
    if (outside) {
        return false;
    }
    float start = fmaxf(t_in, 0.0f);
    if (ND) {
        // __fdividef is within 2 ulps of the quotient (its sign exact), so a pair the exact division calls a hit
        // has a fast exit past the fast entry less a few ulps of either: kNearHit (1e-5 of the larger) is well
        // above that and lets few misses through to the exact pass, which then decides.
        if (!(t_out + kNearHit * fmaxf(fabsf(t_out), start) > start)) {
            return false;
        }
        t_in = -INFINITY;
        t_out = INFINITY;
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const float d = nd_out[f];
            if (d == 0.0f) {
                continue;  // judged above: a parallel face bounds nothing, and one outside already returned
            }
            const float ratio = __fdiv_rn(p.room[f], d);
            if (d < 0.0f) {
                t_in = fmaxf(t_in, ratio);
            } else {
                t_out = fminf(t_out, ratio);
            }
        }
        start = fmaxf(t_in, 0.0f);
    }
    if (!(t_out > start)) {
        return false;
    }
    *t_in_out = start;
    *len_out = __fsub_rn(t_out, start);
    return true;
}

// The vertex layout (the reference's: a log density per vertex, log-linear inside a tet, and degree-1 SH
// per vertex, interpolated): what a tet's walk needs besides its planes, loaded once per tet and kept in
// registers while its box is walked - the four faces' heights over their opposite vertices (barycentric i of
// o + t d is (room_i - t nd_i) / h_i, plane_barycentrics, divided as it divides), the four corners'
// log densities clamped to [-kLogMax, kLogMax] (end_logs' clamp, before the interpolation), and the four
// corners' RGB at this frame's view directions (corner_colors' vertex colours, computed per frame by
// vectorized.vertex_rgb).
constexpr float kLogMax = 30.0f;      // spec.LOG_MAX
constexpr float kPhiSeries = 1e-4f;   // spec.PHI_SERIES
constexpr float kLamSlack = 0.25f;    // spec.LAM_SLACK
constexpr float kSeriesBelow = 1e-2f; // spec.SERIES_BELOW

struct Corners {
    float h[4], lc[4], cr[4], cg[4], cb[4];
};

__device__ __forceinline__ Corners corners_of(const int tet, const float *__restrict__ heights,
                                              const int *__restrict__ tets, const float *__restrict__ vlog,
                                              const float *__restrict__ vrgb) {
    const float4 h = reinterpret_cast<const float4 *>(heights)[tet];
    const int4 vi = reinterpret_cast<const int4 *>(tets)[tet];
    const float hh[4] = {h.x, h.y, h.z, h.w};
    const int ii[4] = {vi.x, vi.y, vi.z, vi.w};
    const float4 *rgb = reinterpret_cast<const float4 *>(vrgb);
    Corners c;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        c.h[k] = hh[k];
        // fminf/fmaxf would turn a NaN into a bound; the reference's clamp keeps it, and so does this.
        const float l = vlog[ii[k]];
        c.lc[k] = l > kLogMax ? kLogMax : (l < -kLogMax ? -kLogMax : l);
        const float4 v = rgb[ii[k]];
        c.cr[k] = v.x;
        c.cg[k] = v.y;
        c.cb[k] = v.z;
    }
    return c;
}

__device__ __forceinline__ float clamp_log(const float l) {
    return l > kLogMax ? kLogMax : (l < -kLogMax ? -kLogMax : l);
}

// spec.colour_weights / vectorized.colour_weights: lam / sum(lam) on a row that is a barycentric (every value
// within [-kLamSlack, 1 + kLamSlack], the sum within kLamSlack of 1, the quotient finite); otherwise the row
// with NaN as 0, clamped to [0, 1] and scaled to sum 1, or a quarter each when nothing is left.
__device__ __forceinline__ void colour_weights(const float lam[4], float w[4]) {
    const float s = lam[0] + lam[1] + lam[2] + lam[3];
    bool ok = fabsf(s - 1.0f) <= kLamSlack;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        ok = ok && lam[k] >= -kLamSlack && lam[k] <= 1.0f + kLamSlack;
    }
    if (ok) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k] = lam[k] / s;
            ok = ok && isfinite(w[k]);
        }
    }
    if (ok) {
        return;
    }
    float cs = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float c = isnan(lam[k]) ? 0.0f : fminf(fmaxf(lam[k], 0.0f), 1.0f);
        w[k] = c;
        cs += c;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        w[k] = cs > 0.0f ? w[k] / cs : 0.25f;
    }
}

// One hit of the vertex layout: its optical depth and its own colour, the two numbers the composite needs
// besides the entry. With the barycentrics at the entry and the exit, the log density runs linearly from
// l_in to l_out (each clamped again, as segment_tau does), so
//     tau = length exp(l_in) phi(l_out - l_in),  phi(q) = expm1(q) / q  (1 + q/2 + q^2/6 under kPhiSeries),
// and the segment adds T_in [c_in (A - B) + c_out B], A = 1 - exp(-tau), B = A / tau - exp(-tau) (its series
// under kSeriesBelow) - linear_segment's, for the segment's tau (the "const" colour term the reference was
// fitted under) - with c_in and c_out the corners' colours under colour_weights at each end. Everything but
// T_in is the segment's own, so the walk leaves g = (A - B) c_in + B c_out and the composite adds T_in g.
//
// The arithmetic is float32 throughout (the reference renderer does tau and the scan in float64): expf and
// expm1f are the accurate ones, a few ulps, and tau carries a relative error of about 1e-6 - far below what the
// composite's own float32 scan and its 1e-4 stop already allow.
__device__ __forceinline__ void vertex_hit(const Planes &p, const Corners &c, const float nd[4], const float start,
                                           const float len, float *tau_out, float g[3]) {
    // plane_barycentrics' and end_logs' operations, rounded as the PyTorch path rounds them (no fused multiply-add,
    // the division correctly rounded): the barycentrics are the part a sliver tet amplifies.
    const float t_end = __fadd_rn(start, len);
    float lam_in[4], lam_out[4];
    float l_in = 0.0f, l_out = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        lam_in[k] = __fdiv_rn(__fsub_rn(p.room[k], __fmul_rn(start, nd[k])), c.h[k]);
        lam_out[k] = __fdiv_rn(__fsub_rn(p.room[k], __fmul_rn(t_end, nd[k])), c.h[k]);
        l_in = __fadd_rn(l_in, __fmul_rn(lam_in[k], c.lc[k]));
        l_out = __fadd_rn(l_out, __fmul_rn(lam_out[k], c.lc[k]));
    }
    const float a = clamp_log(l_in), b = clamp_log(l_out);
    const float q = b - a;
    const float ph = fabsf(q) < kPhiSeries ? 1.0f + q / 2.0f + q * q / 6.0f : expm1f(q) / q;
    const float tau = len * expf(a) * ph;
    const float A = -expm1f(-tau);
    const float B = tau < kSeriesBelow
                        ? tau / 2.0f - tau * tau / 3.0f + tau * tau * tau / 8.0f - tau * tau * tau * tau / 30.0f +
                              tau * tau * tau * tau * tau / 144.0f
                        : A / tau - expf(-tau);
    float wi[4], wo[4];
    colour_weights(lam_in, wi);
    colour_weights(lam_out, wo);
    float ci[3] = {0.0f, 0.0f, 0.0f}, co[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        ci[0] += wi[k] * c.cr[k];
        ci[1] += wi[k] * c.cg[k];
        ci[2] += wi[k] * c.cb[k];
        co[0] += wo[k] * c.cr[k];
        co[1] += wo[k] * c.cg[k];
        co[2] += wo[k] * c.cb[k];
    }
    const float AB = A - B;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
        g[ch] = AB * ci[ch] + B * co[ch];
    }
    *tau_out = tau;
}

// The tet's four vertices as projected pixels, in the pixel-centre units screen_boxes used (pixel j's
// centre is j + 0.5), and the six segments joining them as their endpoint differences. Every segment
// lies inside the tet's projected convex hull, so where the row's centre line v = r + 0.5 crosses them
// is the hull's cross-section at that row, and the smallest and largest crossing are its ends.
//
// The numbers are float32 copies of the float64 projection, so they carry about a millionth of a pixel
// of error, more where a vertex projects far off the frame. A crossing is therefore widened by a pad
// well above that (see hull_range), which can only add a column the plane test then rejects; a column
// the box walk would have hit is never dropped, so the hit set stays the box walk's.
struct Hull {
    float u[4], v[4];
    float du[6], dv[6];
    float umag, vmag;  // the largest |u| and |v| of the four, which scale the slack below
    bool ok;
};

__device__ __forceinline__ Hull hull_of(const int tet, const float *__restrict__ verts,
                                        const int *__restrict__ tets) {
    const int4 vi = reinterpret_cast<const int4 *>(tets)[tet];
    const float4 *vp = reinterpret_cast<const float4 *>(verts);
    const float4 a = vp[vi.x], b = vp[vi.y], c = vp[vi.z], d = vp[vi.w];
    Hull h;
    h.u[0] = a.x; h.v[0] = a.y;
    h.u[1] = b.x; h.v[1] = b.y;
    h.u[2] = c.x; h.v[2] = c.y;
    h.u[3] = d.x; h.v[3] = d.y;
    h.umag = fmaxf(fmaxf(fabsf(h.u[0]), fabsf(h.u[1])), fmaxf(fabsf(h.u[2]), fabsf(h.u[3])));
    h.vmag = fmaxf(fmaxf(fabsf(h.v[0]), fabsf(h.v[1])), fmaxf(fabsf(h.v[2]), fabsf(h.v[3])));
    const int i6[6] = {0, 0, 0, 1, 1, 2};
    const int j6[6] = {1, 2, 3, 2, 3, 3};
    h.ok = (h.umag < 1e30f) && (h.vmag < 1e30f);
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        h.du[s] = __fsub_rn(h.u[j6[s]], h.u[i6[s]]);
        h.dv[s] = __fsub_rn(h.v[j6[s]], h.v[i6[s]]);
    }
    return h;
}

// The hull's columns at row r, as an inclusive integer range in the box rule's own form, clamped to
// the box's columns; false when the row's centre line crosses no segment, or nothing is left.
//
// A segment whose ends lie on opposite sides of the line crosses it at
// u = u_i + (vc - v_i) * du / dv; an end sitting exactly on the line is itself a crossing, and a
// segment lying along the line contributes both its ends. The crossing is a convex combination of the
// endpoints' u, so it lies between them, as it must.
//
// The pad widens the span before the ceil/floor. The vertices are float32 copies of a float64
// projection, and the interpolation adds a few ulps of its own, so the span carries an error of a few
// times 1e-7 times the coordinates' magnitude; the pad is well above that. Widening can only add a
// column the plane test then rejects, never drop one it would accept, so the hit set is the box walk's.
__device__ __forceinline__ bool hull_range(const Hull &h, const int r, const int c0, const int c1, int *lo,
                                           int *hi) {
    if (!h.ok) {
        return false;
    }
    const float vc = (float)r + 0.5f;
    // The slack every decision below is made with: well above the error the float32 copies of the
    // float64 projection carry (a few times 1e-7 of the coordinates' magnitude), and far below a pixel.
    const float slack = 1e-4f + 1e-6f * fmaxf(h.umag, h.vmag);
    const int i6[6] = {0, 0, 0, 1, 1, 2};
    const int j6[6] = {1, 2, 3, 2, 3, 3};
    float umin = INFINITY, umax = -INFINITY;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
        const int i = i6[s], j = j6[s];
        const float a = __fsub_rn(h.v[i], vc), b = __fsub_rn(h.v[j], vc);
        if (fabsf(a) <= slack || fabsf(b) <= slack) {
            // An end lies on the line, or the segment runs along it, or it crosses so close to an end
            // that the interpolation below would be badly conditioned. Either way the crossing, if
            // there is one, lies between the two ends, so take both.
            umin = fminf(umin, fminf(h.u[i], h.u[j]));
            umax = fmaxf(umax, fmaxf(h.u[i], h.u[j]));
        } else if ((a < 0.0f) != (b < 0.0f)) {
            // The ends lie strictly on either side and neither is near the line, so the segment is not
            // near-parallel to it and the crossing is well conditioned: u = u_i + (vc - v_i) * du / dv,
            // a convex combination of the two ends.
            const float u = __fadd_rn(h.u[i], __fmul_rn(-a, __fdividef(h.du[s], h.dv[s])));
            umin = fminf(umin, u);
            umax = fmaxf(umax, u);
        }
    }
    if (!(umin <= umax)) {
        return false;
    }
    // The box rule's own ceil/floor, widened by the pad, then clamped to the box. A span that runs far
    // off the frame is clamped to a range the cast survives rather than dropped: the box's own clamp
    // decides what is on screen, and widening can only add columns the plane test rejects.
    const float pad = 2e-3f + 2e-6f * fmaxf(h.umag, h.vmag);
    const float fl = fmaxf(__fsub_rn(umin, 0.5f) - pad, -1e9f);
    const float fg = fminf(__fadd_rn(umax, 0.5f) + pad, 1e9f);
    const int l = max((int)ceilf(fl), c0);
    const int g = min((int)floorf(fg), c1);
    if (l > g) {
        return false;
    }
    *lo = l;
    *hi = g;
    return true;
}

// Which of the band's rows and columns this tet's box covers, as an inclusive range; false if none.
// The four ranges are screen_boxes' own arrays, int64, so a frame converts nothing.
__device__ __forceinline__ bool box_range(const int64_t *__restrict__ c0s, const int64_t *__restrict__ c1s,
                                          const int64_t *__restrict__ r0s, const int64_t *__restrict__ r1s,
                                          const int tet, const int row0, const int row1, int *c0, int *c1, int *r0,
                                          int *r1) {
    *c0 = (int)c0s[tet];
    *c1 = (int)c1s[tet];
    *r0 = max((int)r0s[tet], row0);
    *r1 = min((int)r1s[tet], row1 - 1);
    return *c0 <= *c1 && *r0 <= *r1;
}

// One tet's hits, walked by a whole warp of 32 lanes and scattered as they are found: lane L takes the
// columns lo+L, lo+L+32, ... of each row's span, so the warp's 32 ray reads are 32 contiguous float4s
// and the serial loop each tet used to run alone is 32 times shorter.
//
// A hit takes its slot from its pixel's own counter, so nothing about the walk has to know how many
// hits there are or in what order they arrive: the columns of a row are independent, the ballots and
// the running exclusive scan the compacted walk needed to place a hit among its tet's pairs are gone,
// and the lanes never wait on one another. The rows are still the box's and the columns still the
// tet's projected hull when the frame's projected vertices are at hand (verts null falls back to the
// box's columns), so the set of hits is exactly what the two walks used to find.
//
// row0..row1 and width are uniform across the warp, and so is the row's span - hull_range reads only
// the tet's own hull and the tet's own box - so every lane takes the same branches.
//
// VTX is the vertex layout's walk: the same rows, spans and slots (the plane test segment<true>'s), and per hit
// the optical depth (in o_len) and the segment's own colour (o_g, three floats per slot) from vertex_hit instead
// of the length; o_tet holds the tet in both, for the composite's tie order. VTX = false is the per-tet walk,
// exactly as it was.
template <bool VTX>
__device__ __forceinline__ void tet_walk(const int tet, const Planes &p, const int64_t *__restrict__ c0s,
                                         const int64_t *__restrict__ c1s, const int64_t *__restrict__ r0s,
                                         const int64_t *__restrict__ r1s, const int row0, const int row1,
                                         const int width, const float *__restrict__ dirs,
                                         const float *__restrict__ verts, const int *__restrict__ tets,
                                         int *__restrict__ counts, int *__restrict__ o_tet, float *__restrict__ o_t,
                                         float *__restrict__ o_len, int *__restrict__ overflow,
                                         const Corners &corners, float *__restrict__ o_g) {
    int c0, c1, r0, r1;
    if (!box_range(c0s, c1s, r0s, r1s, tet, row0, row1, &c0, &c1, &r0, &r1)) {
        return;
    }
    Hull hull;
    // The hull walk only when the tet's four projected vertices are usable; otherwise the box's columns,
    // so a tet is never dropped for the sake of the narrowing.
    bool use_hull = false;
    if (verts != nullptr) {
        hull = hull_of(tet, verts, tets);
        use_hull = hull.ok;
    }
    const float4 *dir = reinterpret_cast<const float4 *>(dirs);
    const int lane = threadIdx.x & 31;
    for (int r = r0; r <= r1; ++r) {
        int lo = c0, hi = c1;
        if (use_hull && !hull_range(hull, r, c0, c1, &lo, &hi)) {
            continue;
        }
        const float4 *d = dir + (size_t)r * width;
        const int groups = (hi - lo) / 32 + 1;  // uniform across the warp
        for (int g = 0; g < groups; ++g) {
            const int c = lo + g * 32 + lane;
            float t_in = 0.0f, len = 0.0f;
            float nd[4];
            bool hit = false;
            if (c <= hi) {
                const float4 v = d[c];
                hit = segment<VTX>(p, v.x, v.y, v.z, &t_in, &len, nd);
            }
            if (hit) {
                const int pix = (r - row0) * width + c;
                const int within = atomicAdd(&counts[pix], 1);
                if (within < kCompCap) {
                    const size_t slot = (size_t)pix * kCompCap + within;
                    if (VTX) {
                        float tau, colour[3];
                        vertex_hit(p, corners, nd, t_in, len, &tau, colour);
                        o_tet[slot] = tet;
                        o_t[slot] = t_in;
                        o_len[slot] = tau;
                        o_g[slot * 3 + 0] = colour[0];
                        o_g[slot * 3 + 1] = colour[1];
                        o_g[slot * 3 + 2] = colour[2];
                    } else {
                        o_tet[slot] = tet;
                        o_t[slot] = t_in;
                        o_len[slot] = len;
                    }
                } else {
                    // The pixel's run is longer than composite_kernel's shared memory holds. Its hits
                    // are not written (the stride keeps them out of the next pixel's part), and the
                    // band's word says the band goes to the PyTorch path, which writes these rows.
                    *overflow = 1;
                }
            }
        }
    }
}

// The band's one geometry walk: the block's 256 threads are eight warps and eight tets, warp w walking
// tet blockIdx.x * kTets + w, and every hit lands in the pixel-major workspace as it is found. counts
// was cleared for the band's pixels by the caller, so its final value is each pixel's run length.
__global__ void walk_kernel(const float *__restrict__ normals, const float *__restrict__ offsets,
                            const float *__restrict__ dirs, const float *__restrict__ origin,
                            const int64_t *__restrict__ c0s, const int64_t *__restrict__ c1s,
                            const int64_t *__restrict__ r0s, const int64_t *__restrict__ r1s,
                            const float *__restrict__ verts, const int *__restrict__ tetsidx, const int row0,
                            const int row1, const int width, const int tets, int *__restrict__ counts,
                            int *__restrict__ o_tet, float *__restrict__ o_t, float *__restrict__ o_len,
                            int *__restrict__ overflow) {
    const int tet = blockIdx.x * kTets + (threadIdx.x >> 5);
    if (tet >= tets) {
        return;
    }
    const Planes p = planes_of(tet, normals, offsets, origin[0], origin[1], origin[2]);
    const Corners none{};
    tet_walk<false>(tet, p, c0s, c1s, r0s, r1s, row0, row1, width, dirs, verts, tetsidx, counts, o_tet, o_t, o_len,
                    overflow, none, nullptr);
}

// The vertex layout's walk: walk_kernel's, plus each tet's Corners, and each hit's tau and colour into the
// workspace (tet_walk<true>). tetsidx is required here (the corners' vertices), the projection is not.
__global__ void walk_vertex_kernel(const float *__restrict__ normals, const float *__restrict__ offsets,
                                   const float *__restrict__ heights, const float *__restrict__ dirs,
                                   const float *__restrict__ origin, const int64_t *__restrict__ c0s,
                                   const int64_t *__restrict__ c1s, const int64_t *__restrict__ r0s,
                                   const int64_t *__restrict__ r1s, const float *__restrict__ verts,
                                   const int *__restrict__ tetsidx, const float *__restrict__ vlog,
                                   const float *__restrict__ vrgb, const int row0, const int row1, const int width,
                                   const int tets, int *__restrict__ counts, int *__restrict__ o_tet,
                                   float *__restrict__ o_t, float *__restrict__ o_len, float *__restrict__ o_g,
                                   int *__restrict__ overflow) {
    const int tet = blockIdx.x * kTets + (threadIdx.x >> 5);
    if (tet >= tets) {
        return;
    }
    const Planes p = planes_of(tet, normals, offsets, origin[0], origin[1], origin[2]);
    const Corners corners = corners_of(tet, heights, tetsidx, vlog, vrgb);
    tet_walk<true>(tet, p, c0s, c1s, r0s, r1s, row0, row1, width, dirs, verts, tetsidx, counts, o_tet, o_t, o_len,
                   overflow, corners, o_g);
}

}  // namespace

// Launches one band: clears the band's per-pixel counters and walks every tet once, writing each hit
// into the pixel-major workspace at its pixel's next slot. The band's overflow word is one int the
// caller has cleared and reads back with the frame's others, so nothing here synchronises. counts
// holds the frame's widest band's pixels (the caller sized it); only the band's own pixels are cleared
// and touched. The compositing that follows reads counts and the workspace in composite.cu.
//
// stream_handle is the card stream this band's walk runs on: 0 (or omitted) means the calling thread's
// current stream, as it always did; any other value is a cudaStream_t the caller holds (round 10: the
// frame walks band k+1 on its own stream while the side stream composites band k, and fast.py passes
// the handle of the stream it wants each half on). The memset of the counters is on that same stream,
// as it must be, so it cannot clear a band the walk on the other stream has already started.
void band(const torch::Tensor &normals, const torch::Tensor &offsets, const torch::Tensor &dirs,
          const torch::Tensor &origin, const torch::Tensor &c0, const torch::Tensor &c1, const torch::Tensor &r0,
          const torch::Tensor &r1, const torch::Tensor &verts, const torch::Tensor &tets_i, int64_t row0, int64_t row1,
          int64_t width, torch::Tensor counts, torch::Tensor o_tet, torch::Tensor o_t, torch::Tensor o_len,
          torch::Tensor overflow, int64_t stream_handle) {
    const int tets = (int)normals.size(0);
    TORCH_CHECK(row1 > row0 && tets > 0, "band: empty band");
    TORCH_CHECK(normals.is_contiguous() && offsets.is_contiguous() && dirs.is_contiguous() && origin.is_contiguous(),
                "band: the mesh and the rays must be contiguous");
    const bool have_verts = verts.numel() > 0;  // without the projected vertices the walk stays the box walk
    if (have_verts) {
        TORCH_CHECK(verts.is_contiguous() && tets_i.is_contiguous(), "band: the projection must be contiguous");
    }
    const int pixels = (int)((row1 - row0) * width);
    const long long slots = (long long)pixels * kCompCap;
    TORCH_CHECK(counts.numel() >= pixels && o_tet.numel() >= slots && o_t.numel() >= slots &&
                    o_len.numel() >= slots && overflow.numel() >= 1,
                "band: the pixel-major workspace is too small for this band");
    cudaStream_t cur = at::cuda::getCurrentCUDAStream();
    cudaStream_t stream = stream_handle != 0 ? reinterpret_cast<cudaStream_t>(stream_handle) : cur;
    int *countsp = counts.data_ptr<int>();
    cudaMemsetAsync(countsp, 0, (size_t)pixels * sizeof(int), stream);
    const int blocks = (tets + kTets - 1) / kTets;  // one warp per tet: eight tets, eight warps, per block
    walk_kernel<<<blocks, kBlock, 0, stream>>>(normals.data_ptr<float>(), offsets.data_ptr<float>(),
                                               dirs.data_ptr<float>(), origin.data_ptr<float>(),
                                               c0.data_ptr<int64_t>(), c1.data_ptr<int64_t>(),
                                               r0.data_ptr<int64_t>(), r1.data_ptr<int64_t>(),
                                               have_verts ? verts.data_ptr<float>() : nullptr,
                                               have_verts ? tets_i.data_ptr<int>() : nullptr, (int)row0, (int)row1,
                                               (int)width, tets, countsp, o_tet.data_ptr<int>(),
                                               o_t.data_ptr<float>(), o_len.data_ptr<float>(),
                                               overflow.data_ptr<int>());
}

// The vertex layout's band: band() with the reference's per-vertex model. heights [T, 4] (the faces' heights
// over their opposite vertices), tets_i [T, 4] int32 (required: the corners' vertices), vlog [V] (the log
// densities) and vrgb [V, 4] (the frame's vertex colours, the fourth unused), all float32 and contiguous; per
// hit o_tet holds the tet, o_t the entry, o_len the optical depth and o_g [slots * 3] the segment's own colour. The
// counters,
// the overflow word, the projection's use and the stream are band()'s.
void band_vertex(const torch::Tensor &normals, const torch::Tensor &offsets, const torch::Tensor &heights,
                 const torch::Tensor &dirs, const torch::Tensor &origin, const torch::Tensor &c0,
                 const torch::Tensor &c1, const torch::Tensor &r0, const torch::Tensor &r1, const torch::Tensor &verts,
                 const torch::Tensor &tets_i, const torch::Tensor &vlog, const torch::Tensor &vrgb, int64_t row0,
                 int64_t row1, int64_t width, torch::Tensor counts, torch::Tensor o_tet, torch::Tensor o_t,
                 torch::Tensor o_len, torch::Tensor o_g, torch::Tensor overflow, int64_t stream_handle) {
    const int tets = (int)normals.size(0);
    TORCH_CHECK(row1 > row0 && tets > 0, "band_vertex: empty band");
    TORCH_CHECK(normals.is_contiguous() && offsets.is_contiguous() && dirs.is_contiguous() && origin.is_contiguous(),
                "band_vertex: the mesh and the rays must be contiguous");
    TORCH_CHECK(heights.is_contiguous() && heights.scalar_type() == torch::kFloat32 &&
                    heights.numel() == (int64_t)tets * 4,
                "band_vertex: heights must be [T, 4] float32, contiguous");
    TORCH_CHECK(tets_i.is_contiguous() && tets_i.scalar_type() == torch::kInt32 &&
                    tets_i.numel() == (int64_t)tets * 4,
                "band_vertex: tets_i must be [T, 4] int32, contiguous");
    TORCH_CHECK(vlog.is_contiguous() && vlog.scalar_type() == torch::kFloat32 && vrgb.is_contiguous() &&
                    vrgb.scalar_type() == torch::kFloat32 && vrgb.dim() == 2 && vrgb.size(1) == 4 &&
                    vrgb.size(0) == vlog.numel(),
                "band_vertex: vlog [V] and vrgb [V, 4] must be float32, contiguous");
    const bool have_verts = verts.numel() > 0;
    if (have_verts) {
        TORCH_CHECK(verts.is_contiguous(), "band_vertex: the projection must be contiguous");
    }
    const int pixels = (int)((row1 - row0) * width);
    const long long slots = (long long)pixels * kCompCap;
    TORCH_CHECK(counts.numel() >= pixels && o_tet.numel() >= slots && o_t.numel() >= slots &&
                    o_len.numel() >= slots && o_g.numel() >= slots * 3 && overflow.numel() >= 1,
                "band_vertex: the pixel-major workspace is too small for this band");
    cudaStream_t cur = at::cuda::getCurrentCUDAStream();
    cudaStream_t stream = stream_handle != 0 ? reinterpret_cast<cudaStream_t>(stream_handle) : cur;
    int *countsp = counts.data_ptr<int>();
    cudaMemsetAsync(countsp, 0, (size_t)pixels * sizeof(int), stream);
    const int blocks = (tets + kTets - 1) / kTets;
    walk_vertex_kernel<<<blocks, kBlock, 0, stream>>>(
        normals.data_ptr<float>(), offsets.data_ptr<float>(), heights.data_ptr<float>(), dirs.data_ptr<float>(),
        origin.data_ptr<float>(), c0.data_ptr<int64_t>(), c1.data_ptr<int64_t>(), r0.data_ptr<int64_t>(),
        r1.data_ptr<int64_t>(), have_verts ? verts.data_ptr<float>() : nullptr, tets_i.data_ptr<int>(),
        vlog.data_ptr<float>(), vrgb.data_ptr<float>(), (int)row0, (int)row1, (int)width, tets, countsp,
        o_tet.data_ptr<int>(), o_t.data_ptr<float>(), o_len.data_ptr<float>(), o_g.data_ptr<float>(),
        overflow.data_ptr<int>());
}

// The compositing of one band, in composite.cu: the same extension module, bound here. stream_handle
// is the card stream to launch on, 0 meaning the current one (see band above).
void composite(const torch::Tensor &sigma, const torch::Tensor &rgb, torch::Tensor out, torch::Tensor counts,
               torch::Tensor o_tet, torch::Tensor o_t, torch::Tensor o_len, torch::Tensor overflow,
               double background, int64_t stream_handle);
void composite_vertex(torch::Tensor out, torch::Tensor counts, torch::Tensor o_tet, torch::Tensor o_t,
                      torch::Tensor o_len, torch::Tensor o_g, torch::Tensor overflow, double background,
                      int64_t stream_handle);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("band", &band, "one band of pixel rows: every hit walked once into the pixel-major workspace",
          pybind11::arg("normals"), pybind11::arg("offsets"), pybind11::arg("dirs"), pybind11::arg("origin"),
          pybind11::arg("c0"), pybind11::arg("c1"), pybind11::arg("r0"), pybind11::arg("r1"),
          pybind11::arg("verts"), pybind11::arg("tets_i"), pybind11::arg("row0"), pybind11::arg("row1"),
          pybind11::arg("width"), pybind11::arg("counts"), pybind11::arg("o_tet"), pybind11::arg("o_t"),
          pybind11::arg("o_len"), pybind11::arg("overflow"), pybind11::arg("stream_handle") = 0);
    m.def("composite", &composite, "one band's workspace: sorted by entry and composited front to back",
          pybind11::arg("sigma"), pybind11::arg("rgb"), pybind11::arg("out"), pybind11::arg("counts"),
          pybind11::arg("o_tet"), pybind11::arg("o_t"), pybind11::arg("o_len"), pybind11::arg("overflow"),
          pybind11::arg("background"), pybind11::arg("stream_handle") = 0);
    m.def("band_vertex", &band_vertex,
          "one band of the per-vertex layout: every hit walked once, with its optical depth and its own colour",
          pybind11::arg("normals"), pybind11::arg("offsets"), pybind11::arg("heights"), pybind11::arg("dirs"),
          pybind11::arg("origin"), pybind11::arg("c0"), pybind11::arg("c1"), pybind11::arg("r0"), pybind11::arg("r1"),
          pybind11::arg("verts"), pybind11::arg("tets_i"), pybind11::arg("vlog"), pybind11::arg("vrgb"),
          pybind11::arg("row0"), pybind11::arg("row1"), pybind11::arg("width"), pybind11::arg("counts"),
          pybind11::arg("o_tet"), pybind11::arg("o_t"), pybind11::arg("o_len"), pybind11::arg("o_g"),
          pybind11::arg("overflow"), pybind11::arg("stream_handle") = 0);
    m.def("composite_vertex", &composite_vertex,
          "one band's per-vertex workspace: sorted by entry and composited front to back",
          pybind11::arg("out"), pybind11::arg("counts"), pybind11::arg("o_tet"), pybind11::arg("o_t"),
          pybind11::arg("o_len"), pybind11::arg("o_g"), pybind11::arg("overflow"), pybind11::arg("background"),
          pybind11::arg("stream_handle") = 0);
}
