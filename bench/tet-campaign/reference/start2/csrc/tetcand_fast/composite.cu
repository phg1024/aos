// The compositing of one band, on the card, in place of the PyTorch path's int64 key sort, global
// float64 running sum, exp/expm1 and two index_adds over ~9 million pairs a lego frame.
//
// The candidate walk (candidates.cu) has already put the band's hits where they belong: each pixel of
// the band owns kCompCap slots of a pixel-major workspace (o_tet int32, o_t and o_len float32) and has
// taken them from its own counter as the walk found them, so counts[p] is the pixel's run length and
// its segments start at p * kCompCap. That is all the bookkeeping the compositing needs - no histogram
// of a pair list, no prefix sum of it, no scatter through it - and what is left is the walk itself:
//
//   composite_kernel, one block per pixel of the band per bucket of run lengths: gather the run into
//   shared memory, sort it by entry (ties below) with Batcher's bitonic network (the segments must be walked front
//   to back; absent slots carry the key +infinity, so they never pass a real one), and composite it
//   with all 128 threads. A bucket takes the runs of (CAP/2, CAP] and its shared memory is sized for
//   CAP alone, so a pixel pays only for the length it has.
//
// The order the walk left the segments in is arbitrary - a lane's hit took its slot whenever it got
// there - and that costs nothing, because the sort is the first thing done to them.
//
//    The walk is a scan, not a loop. With the segments sorted and tau_i = sigma[tet_i] * length_i, the
//    transmittance entering segment i is exp(-S_{i-1}) for S the running sum of the taus, so its weight
//    is exp(-S_{i-1}) - exp(-S_i) and
//
//        color = sum_i (E_{i-1} - E_i) * rgb[tet_i],   E_i = exp(-S_i)
//
//    which is the same product of exponentials the serial front-to-back walk accumulates, with one
//    expf per segment and no dependency between the segments. A segment whose entering transmittance
//    is below 1e-4 (S_{i-1} past -log 1e-4) is masked out: everything from there - the colour and the
//    background's remaining share alike - is bounded by 1e-4 in absolute terms, far inside the quality
//    bar (the campaign's worst frame sits above 60 dB). The background sees the depth the walk reached
//    before it stopped, which is the largest S_i among the segments that stayed, so
//
//        color += background * exp(-accum)
//
//    the way the PyTorch path's index_add of each run's total does.
//
// A pixel with no segments is written by no bucket at all, which is what the PyTorch path's background
// term gives it (exp(-0) = 1): the caller fills the frame's image with the background before the bands
// run, and every pixel that has work has it overwritten here.
//
// The float32 walk is not bit-identical to the float64 scan - it differs by the rounding of a sum of a
// few hundred terms, a few parts in 1e6 - which is the size of the reference path's own index_add
// run-to-run noise. Entries need no key transform for the sort: the candidate stage clamps them at 0
// and they are finite, and non-negative float32s sort as their bits.

#include <climits>

#include <cuda_runtime.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include "common.cuh"

namespace {

constexpr int kCompBlock = 128;    // threads per pixel in the composite kernel
constexpr float kStopTau = 9.2104f;  // -log(1e-4): the optical depth the walk stops at

// The sort's order: by entry, and between equal entries by what the slots hold. A pixel's hits take their slots
// in whatever order the walk's atomics hand them out, so an order by entry alone leaves exactly tied entries (a ray
// through an edge or a vertex, a grazing hit) in a run-dependent order, and the float32 scan then differs from run
// to run by a few 1e-6 (the S6 card test's repeat misses, in both layouts). Ties are broken by the tet on the
// per-tet layout (a tet is in a pixel's run at most once, so (entry, tet) is a total order, and the reference's
// own tie order); on the vertex layout, which keeps no tet per slot, by the optical depth and then the colour g,
// read from the workspace only on an exact tie. Two vertex slots equal in all five are the same segment as far as
// the composite can tell, so their order changes nothing, and the sorted run - hence the pixel - is the same on
// every run. (Carrying the tet there instead, a fourth array through the sort and a fourth word per slot, cost
// the vertex frames about 10%.) Absent slots carry the key +infinity and compare equal among themselves.
//
// VTX: tb and ta are the slots' positions in the run and g its colours (o_g at the run's start); otherwise tets.
template <bool VTX>
__device__ __forceinline__ bool after(const float ka, const float la, const int ta, const float kb, const float lb,
                                      const int tb, const float *__restrict__ g) {
    if (ka != kb) {
        return ka > kb;
    }
    if (!VTX) {
        return ta > tb;
    }
    if (!(ka < INFINITY) || la != lb) {
        return ka < INFINITY && la > lb;
    }
    const float *a = g + (size_t)ta * 3, *b = g + (size_t)tb * 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        if (a[c] != b[c]) {
            return a[c] > b[c];
        }
    }
    return false;
}

// Batcher's bitonic sort over the CAP slots of shared memory, CAP a power of two: the stages of the
// classic network, where a stage of span k and half-span j compares the pairs (i, i ^ j) whose partner
// lies above it, ascending in the lower half of each k block and descending in the upper, in after()'s
// order. The three arrays move together. Absent slots carry the key +infinity, so they never pass a real
// one and the real keys end up sorted in front.
template <int CAP, bool VTX>
__device__ __forceinline__ void sort_run(float *__restrict__ skey, float *__restrict__ slen,
                                         int *__restrict__ stet, const float *__restrict__ g) {
    for (int k = 2; k <= CAP; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < CAP; i += kCompBlock) {
                const int l = i ^ j;
                if (l <= i) {
                    continue;
                }
                const bool up = (i & k) == 0;
                if ((up && after<VTX>(skey[i], slen[i], stet[i], skey[l], slen[l], stet[l], g)) ||
                    (!up && after<VTX>(skey[l], slen[l], stet[l], skey[i], slen[i], stet[i], g))) {
                    const float t = skey[i];
                    skey[i] = skey[l];
                    skey[l] = t;
                    const float a = slen[i];
                    slen[i] = slen[l];
                    slen[l] = a;
                    const int v = stet[i];
                    stet[i] = stet[l];
                    stet[l] = v;
                }
            }
            __syncthreads();
        }
    }
}

// One block per pixel of the band, for the runs of (CAP/2, CAP]; every other pixel's run belongs to
// another bucket, and an empty pixel keeps the background the caller wrote.
//
// VTX is the per-vertex layout (band_vertex's workspace): o_len holds each segment's optical depth, o_g
// [slots * 3] its own colour g = (A - B) c_in + B c_out, and o_tet is unused - the sort carries each segment's
// position in the run instead of its tet, and the segment adds T_in g, T_in = exp(-S_{i-1}) the same
// transmittance the per-tet path weights by (E_{i-1} - E_i = T_in A, times its constant colour). The stop at
// kStopTau and the background's depth are the same. VTX = false is the per-tet kernel, its sort now also in
// after()'s order.
template <int CAP, bool VTX>
__global__ void composite_kernel(const int *__restrict__ counts, const int *__restrict__ o_tet,
                                 const float *__restrict__ o_t, const float *__restrict__ o_len,
                                 const float *__restrict__ sigma, const float *__restrict__ rgb,
                                 float *__restrict__ out, const float background,
                                 const int *__restrict__ overflow, const float *__restrict__ o_g) {
    constexpr int PREV = CAP == 64 ? 0 : CAP / 2;  // the bucket below takes the shorter runs
    constexpr int PER = CAP < kCompBlock ? 1 : CAP / kCompBlock;  // segments per thread: this bucket's own share
    __shared__ float skey[CAP];
    __shared__ float slen[CAP];
    __shared__ int stet[CAP];
    __shared__ float sh[kCompBlock / 32];
    if (*overflow != 0) {
        return;  // the band will be rendered the PyTorch way, which writes these pixels itself
    }
    const int p = blockIdx.x;
    const int beg = p * kCompCap, n = counts[p];
    if (n <= PREV || n > CAP) {
        return;
    }
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int i = tid; i < n; i += kCompBlock) {
        skey[i] = o_t[beg + i];
        slen[i] = o_len[beg + i];
        stet[i] = VTX ? i : o_tet[beg + i];
    }
    for (int i = n + tid; i < CAP; i += kCompBlock) {
        skey[i] = INFINITY;  // absent segments sort behind the real ones
        stet[i] = INT_MAX;
    }
    __syncthreads();
    sort_run<CAP, VTX>(skey, slen, stet, VTX ? o_g + (size_t)beg * 3 : nullptr);
    // Each thread's contiguous chunk of the sorted run, its optical depths and their sum.
    float tau[PER];
    float part = 0.0f;
    for (int q = 0; q < PER; ++q) {
        const int i = tid * PER + q;
        const float t = (i < n) ? (VTX ? slen[i] : __fmul_rn(sigma[stet[i]], slen[i])) : 0.0f;
        tau[q] = t;
        part = __fadd_rn(part, t);
    }
    // The exclusive scan of the threads' sums: the depth each thread's chunk starts after.
    float incl = part;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float other = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) {
            incl += other;
        }
    }
    if (lane == 31) {
        // Only the lane that holds the warp's inclusive sum writes it: every lane would otherwise
        // race on the slot, and a lane 0 (whose incl equals its own part) would zero the carry.
        sh[tid >> 5] = incl;
    }
    __syncthreads();
    if (tid == 0) {
        float run = 0.0f;
#pragma unroll
        for (int w = 0; w < kCompBlock / 32; ++w) {
            const float t = sh[w];
            sh[w] = run;
            run += t;
        }
    }
    __syncthreads();
    // sh[w] now holds the depth before warp w, so this thread's chunk starts there plus the depth of
    // this warp's lower lanes: the inclusive sum of the lane below, taken as it is. It used to be incl - part,
    // which cancels when this thread's own part dwarfs what lies before it - the reference's vertex fits have
    // segments of tau 1e6-1e8 (an exp(30) corner over a long chord), and at 1e8 a float32 ulp is 8, so the
    // depth in front, a few units, came out as 0 or 8 and the chunk's segments ahead of the opaque one were
    // weighted by e^(+-several) (the S6 card test's lego and ship misses, up to 0.2; dump_start2 showed the
    // card's slots composited sequentially giving the reference renderer's pixel exactly).
    float excl = __shfl_up_sync(0xffffffffu, incl, 1);
    if (lane == 0) {
        excl = 0.0f;
    }
    float before = __fadd_rn(sh[tid >> 5], excl);
    __syncthreads();  // sh is reused below for the per-warp maxima: every warp must have read its
    // carry first, or a fast warp's keep would overwrite a slow warp's carry.
    // The weights and the colour, and the depth the walk reached before it stopped.
    float cr = 0.0f, cg = 0.0f, cb = 0.0f, keep = -1.0f;
    float s = before;
    float e = expf(-before);  // the transmittance entering this thread's first segment
    for (int q = 0; q < PER; ++q) {
        const int i = tid * PER + q;
        s = __fadd_rn(s, tau[q]);
        const float ec = expf(-s);
        if (i < n && before <= kStopTau) {
            if (VTX) {
                const float *g = o_g + ((size_t)beg + stet[i]) * 3;
                cr += e * g[0];
                cg += e * g[1];
                cb += e * g[2];
            } else {
                const float w = __fsub_rn(e, ec);
                const float3 c = reinterpret_cast<const float3 *>(rgb)[stet[i]];
                cr += w * c.x;
                cg += w * c.y;
                cb += w * c.z;
            }
            keep = s;
        }
        e = ec;
        before = s;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        cr += __shfl_xor_sync(0xffffffffu, cr, d);
        cg += __shfl_xor_sync(0xffffffffu, cg, d);
        cb += __shfl_xor_sync(0xffffffffu, cb, d);
        keep = fmaxf(keep, __shfl_xor_sync(0xffffffffu, keep, d));
    }
    // The warp's totals go to shared memory so the block can add them: the walk is spread over all
    // four warps, so thread 0's warp-only sum is only a quarter of the pixel's colour.
    __shared__ float sred[kCompBlock / 32][4];
    if (lane == 0) {
        sred[tid >> 5][0] = cr;
        sred[tid >> 5][1] = cg;
        sred[tid >> 5][2] = cb;
        sred[tid >> 5][3] = keep;
    }
    __syncthreads();
    if (tid != 0) {
        return;
    }
    float accum = 0.0f;
    cr = 0.0f;
    cg = 0.0f;
    cb = 0.0f;
#pragma unroll
    for (int w = 0; w < kCompBlock / 32; ++w) {
        cr += sred[w][0];
        cg += sred[w][1];
        cb += sred[w][2];
        accum = fmaxf(accum, sred[w][3]);
    }
    const float left = background * expf(-accum);
    float *o = out + (size_t)p * 3;
    o[0] = cr + left;
    o[1] = cg + left;
    o[2] = cb + left;
}

// The six buckets of run lengths, each its own launch on stream, in the order they always ran.
template <bool VTX>
void launch_buckets(const int pixels, cudaStream_t stream, const int *countsp, const int *otetp, const float *otp,
                    const float *olenp, const float *sigp, const float *rgbp, float *outp, const float bg,
                    const int *ovf, const float *ogp) {
#define TETCAND_BUCKET(CAP)                                                                                   \
    composite_kernel<CAP, VTX><<<pixels, kCompBlock, 0, stream>>>(countsp, otetp, otp, olenp, sigp, rgbp, outp, \
                                                                  bg, ovf, ogp)
    TETCAND_BUCKET(64);
    TETCAND_BUCKET(128);
    TETCAND_BUCKET(256);
    TETCAND_BUCKET(512);
    TETCAND_BUCKET(1024);
    TETCAND_BUCKET(2048);
#undef TETCAND_BUCKET
}

}  // namespace

// Composites one band's pixel-major workspace, the one the candidate walk filled for it, into out
// [pixels, 3] (a slice of the frame's image). counts holds each pixel's run length, as the walk left
// it. overflow is one int the caller has cleared, set when a pixel's run is longer than the composite
// kernel holds: the caller then renders that band the PyTorch way, into these same rows, so what the
// walk did or did not write for a flagged band never reaches the image. Nothing here synchronises.
//
// stream_handle is the card stream the six bucket launches run on: 0 (or omitted) is the calling
// thread's current stream, as always; otherwise a cudaStream_t the caller holds, which is how round
// 10 drives band k's compositing on a side stream while band k+1 is walked on the frame's stream.
void composite(const torch::Tensor &sigma, const torch::Tensor &rgb, torch::Tensor out, torch::Tensor counts,
               torch::Tensor o_tet, torch::Tensor o_t, torch::Tensor o_len, torch::Tensor overflow,
               double background, int64_t stream_handle) {
    const int pixels = (int)out.size(0);
    TORCH_CHECK(pixels > 0 && pixels < (1 << 30), "composite: bad band size");
    TORCH_CHECK(sigma.is_contiguous() && rgb.is_contiguous() && out.is_contiguous(),
                "composite: the inputs must be contiguous");
    const long long slots = (long long)pixels * kCompCap;
    TORCH_CHECK(counts.numel() >= pixels && o_tet.numel() >= slots && o_t.numel() >= slots &&
                    o_len.numel() >= slots && overflow.numel() >= 1,
                "composite: workspaces too small");
    cudaStream_t cur = at::cuda::getCurrentCUDAStream();
    cudaStream_t stream = stream_handle != 0 ? reinterpret_cast<cudaStream_t>(stream_handle) : cur;
    const int *countsp = counts.data_ptr<int>();
    const int *otetp = o_tet.data_ptr<int>();
    const float *otp = o_t.data_ptr<float>();
    const float *olenp = o_len.data_ptr<float>();
    float *outp = out.data_ptr<float>();
    const float *sigp = sigma.data_ptr<float>();
    const float *rgbp = rgb.data_ptr<float>();
    const float bg = (float)background;
    const int *ovf = overflow.data_ptr<int>();
    launch_buckets<false>(pixels, stream, countsp, otetp, otp, olenp, sigp, rgbp, outp, bg, ovf, nullptr);
}

// The per-vertex layout's band (band_vertex's workspace): o_len holds the optical depths and o_g [slots * 3]
// the segments' own colours; the buckets, the overflow word and the stream are composite()'s.
void composite_vertex(torch::Tensor out, torch::Tensor counts, torch::Tensor o_t, torch::Tensor o_len,
                      torch::Tensor o_g, torch::Tensor overflow, double background, int64_t stream_handle) {
    const int pixels = (int)out.size(0);
    TORCH_CHECK(pixels > 0 && pixels < (1 << 30), "composite_vertex: bad band size");
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kFloat32,
                "composite_vertex: out must be float32, contiguous");
    const long long slots = (long long)pixels * kCompCap;
    TORCH_CHECK(counts.numel() >= pixels && o_t.numel() >= slots && o_len.numel() >= slots &&
                    o_g.numel() >= slots * 3 && overflow.numel() >= 1,
                "composite_vertex: workspaces too small");
    cudaStream_t cur = at::cuda::getCurrentCUDAStream();
    cudaStream_t stream = stream_handle != 0 ? reinterpret_cast<cudaStream_t>(stream_handle) : cur;
    launch_buckets<true>(pixels, stream, counts.data_ptr<int>(), nullptr, o_t.data_ptr<float>(),
                         o_len.data_ptr<float>(), nullptr, nullptr, out.data_ptr<float>(), (float)background,
                         overflow.data_ptr<int>(), o_g.data_ptr<float>());
}
