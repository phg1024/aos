// The training renderer's kernels: trainer.py's "torch" backend, one pixel or one candidate pair a thread, float32.
// find_hits: tetref.segments' plane test on every candidate pair of a band (two passes: count, then write).
// composite_forward / composite_backward: one thread a pixel over its sorted run of segments; the backward walks
// front to back again and accumulates into grad_sigma [T] and grad_rgb ([T, 3] or [T, 4, 3]) with atomics, and with
// geom into the planes' gradients (grad_normals [T, 4, 3], grad_offsets [T, 4], grad_heights [T, 4]).
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr float kSeriesBelow = 1e-2f;  // spec.SERIES_BELOW

#define CHECK_INPUT(x, type)                                                                   \
  TORCH_CHECK((x).is_cuda() && (x).is_contiguous() && (x).scalar_type() == (type), #x, \
              " must be a contiguous CUDA tensor of the expected dtype")

// The candidate pair i of a band: the tet whose [cand[t], cand[t + 1]) holds i (cand non-decreasing, cand[0] = 0,
// cand[T] = total > i), then its column and row in the tet's clipped box.
__device__ __forceinline__ int64_t tet_of(const int64_t* cand, int64_t T, int64_t i) {
  int64_t lo = 0, hi = T - 1;
  while (lo < hi) {
    int64_t mid = (lo + hi + 1) >> 1;
    if (cand[mid] <= i) lo = mid; else hi = mid - 1;
  }
  return lo;
}

// tetref.segments: entry and exit from the four outward face planes; false when the ray misses the tet.
__device__ __forceinline__ bool segment(const float* n, const float* b, float ox, float oy, float oz, float dx,
                                        float dy, float dz, float* t_in, float* t_out) {
  float tin = -INFINITY, tout = INFINITY;
  bool outside = false;
  for (int f = 0; f < 4; ++f) {
    const float* nf = n + 3 * f;
    float nd = nf[0] * dx + nf[1] * dy + nf[2] * dz;
    float room = b[f] - (nf[0] * ox + nf[1] * oy + nf[2] * oz);
    float ratio = room / (nd == 0.f ? 1.f : nd);
    if (nd < 0.f) tin = fmaxf(tin, ratio);
    else if (nd > 0.f) tout = fminf(tout, ratio);
    else if (room < 0.f) outside = true;
  }
  tin = fmaxf(tin, 0.f);
  *t_in = tin;
  *t_out = tout;
  return tout > tin && !outside;
}

__global__ void hits_kernel(const float* __restrict__ normals, const float* __restrict__ offsets, float ox, float oy,
                            float oz, const float* __restrict__ dirs, const int64_t* __restrict__ x0,
                            const int64_t* __restrict__ width, const int64_t* __restrict__ y0,
                            const int64_t* __restrict__ cand, int64_t T, int64_t total, int64_t row0, int64_t W,
                            int* __restrict__ counter, int64_t* __restrict__ out_pix, int* __restrict__ out_tet,
                            float* __restrict__ out_tin, float* __restrict__ out_len, bool write) {
  for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < total; i += (int64_t)gridDim.x * blockDim.x) {
    int64_t t = tet_of(cand, T, i);
    int64_t local = i - cand[t];
    int64_t w = width[t];
    int64_t col = x0[t] + local % w, row = y0[t] + local / w;
    int64_t pix = row * W + col;
    const float* d = dirs + 3 * pix;
    float tin, tout;
    if (!segment(normals + 12 * t, offsets + 4 * t, ox, oy, oz, d[0], d[1], d[2], &tin, &tout)) continue;
    int k = atomicAdd(counter, 1);
    if (write) {
      out_pix[k] = pix - row0 * W;
      out_tet[k] = (int)t;
      out_tin[k] = tin;
      out_len[k] = tout - tin;
    }
  }
}

// spec.linear_segment's A and B, and their derivatives in tau.
__device__ __forceinline__ void linear_ab(float x, float* A, float* B, float* dA, float* dB) {
  float e = expf(-x);
  *A = -expm1f(-x);
  *dA = e;
  if (x < kSeriesBelow) {
    float x2 = x * x, x3 = x2 * x, x4 = x3 * x;
    *B = x / 2.f - x2 / 3.f + x3 / 8.f - x4 / 30.f + x4 * x / 144.f;
    *dB = 0.5f - 2.f * x / 3.f + 3.f * x2 / 8.f - 2.f * x3 / 15.f + 5.f * x4 / 144.f;
  } else {
    *B = *A / x - e;
    *dB = (x * e - *A) / (x * x) + e;
  }
}

// One segment's colour factor own (its contribution is T own), d own / d tau, and with corners the weights each
// corner's colour gets in own: wa = A - B at the entry's barycentrics, wb = B at the exit's.
struct Seg {
  float own[3], down[3], lin[4], lout[4], a_b, b, alpha;
};

__device__ __forceinline__ void seg_colour(Seg* s, bool corner, int64_t t, float tau, float tin, float len,
                                           const float* __restrict__ rgb, const float* __restrict__ normals,
                                           const float* __restrict__ offsets, const float* __restrict__ heights,
                                           float ox, float oy, float oz, const float* d) {
  if (!corner) {
    float a = -expm1f(-tau), e = expf(-tau);
    s->alpha = a;
    for (int c = 0; c < 3; ++c) {
      s->own[c] = a * rgb[3 * t + c];
      s->down[c] = e * rgb[3 * t + c];
    }
    return;
  }
  float A, B, dA, dB;
  linear_ab(tau, &A, &B, &dA, &dB);
  s->a_b = A - B;
  s->b = B;
  float cin[3] = {0.f, 0.f, 0.f}, cout[3] = {0.f, 0.f, 0.f};
  for (int f = 0; f < 4; ++f) {
    const float* nf = normals + 12 * t + 3 * f;
    float nd = nf[0] * d[0] + nf[1] * d[1] + nf[2] * d[2];
    float room = offsets[4 * t + f] - (nf[0] * ox + nf[1] * oy + nf[2] * oz);
    float h = heights[4 * t + f];
    s->lin[f] = (room - tin * nd) / h;
    s->lout[f] = (room - (tin + len) * nd) / h;
    const float* cf = rgb + 12 * t + 3 * f;
    for (int c = 0; c < 3; ++c) {
      cin[c] += s->lin[f] * cf[c];
      cout[c] += s->lout[f] * cf[c];
    }
  }
  for (int c = 0; c < 3; ++c) {
    s->own[c] = cin[c] * (A - B) + cout[c] * B;
    s->down[c] = cin[c] * (dA - dB) + cout[c] * dB;
  }
}

__global__ void forward_kernel(int64_t P, const int64_t* __restrict__ starts, const int* __restrict__ tet,
                               const float* __restrict__ t_in, const float* __restrict__ length,
                               const float* __restrict__ sigma, const float* __restrict__ rgb, bool corner,
                               const float* __restrict__ normals, const float* __restrict__ offsets,
                               const float* __restrict__ heights, float ox, float oy, float oz,
                               const float* __restrict__ dirs, int64_t pix0, float background,
                               float* __restrict__ out) {
  int64_t p = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (p >= P) return;
  const float* d = dirs + 3 * (pix0 + p);
  float logT = 0.f, acc[3] = {0.f, 0.f, 0.f};
  Seg s;
  for (int64_t k = starts[p]; k < starts[p + 1]; ++k) {
    int64_t t = tet[k];
    float tau = sigma[t] * length[k];
    float T = expf(-logT);
    seg_colour(&s, corner, t, tau, t_in[k], length[k], rgb, normals, offsets, heights, ox, oy, oz, d);
    for (int c = 0; c < 3; ++c) acc[c] += T * s.own[c];
    logT += tau;
  }
  float left = background * expf(-logT);
  for (int c = 0; c < 3; ++c) out[3 * p + c] = acc[c] + left;
}

// trainer.torch_backward's geometry part for one segment: the gradients to its tet's planes. dlen = dL/dtau sigma.
// t = (b - n . o) / (n . d) for the entry and the exit face: dt/db = 1 / (n . d), dt/dn = -x / (n . d), x = o + t d.
// Corner layout: lam_f(t) = (b_f - n_f . o - t n_f . d) / h_f, with dL/dlam_f = T (A - B) g . C_f at the entry and
// T B g . C_f at the exit. The entry and exit faces are chosen again as segment() chose them (first on a tie).
__device__ __forceinline__ void plane_grads(const Seg* s, bool corner, int64_t t, float dlen, float T, const float* g,
                                            float tin, float len, const float* __restrict__ rgb,
                                            const float* __restrict__ normals, const float* __restrict__ offsets,
                                            const float* __restrict__ heights, float ox, float oy, float oz,
                                            const float* d, float* __restrict__ grad_normals,
                                            float* __restrict__ grad_offsets, float* __restrict__ grad_heights) {
  float nd[4], best_in = -INFINITY, best_out = INFINITY;
  int entry = 0, exit_ = 0;
  for (int f = 0; f < 4; ++f) {
    const float* nf = normals + 12 * t + 3 * f;
    nd[f] = nf[0] * d[0] + nf[1] * d[1] + nf[2] * d[2];
    float room = offsets[4 * t + f] - (nf[0] * ox + nf[1] * oy + nf[2] * oz);
    float ratio = room / (nd[f] == 0.f ? 1.f : nd[f]);
    if (nd[f] < 0.f && ratio > best_in) { best_in = ratio; entry = f; }
    if (nd[f] > 0.f && ratio < best_out) { best_out = ratio; exit_ = f; }
  }
  bool clamped = best_in <= 0.f;
  float tout = tin + len;
  float xin[3] = {ox + tin * d[0], oy + tin * d[1], oz + tin * d[2]};
  float xout[3] = {ox + tout * d[0], oy + tout * d[1], oz + tout * d[2]};
  float dt_in = -dlen, dt_out = dlen;
  if (corner) {
    for (int f = 0; f < 4; ++f) {
      const float* cf = rgb + 12 * t + 3 * f;
      float gc = g[0] * cf[0] + g[1] * cf[1] + g[2] * cf[2];
      float dli = T * s->a_b * gc, dlo = T * s->b * gc;
      float h = heights[4 * t + f];
      dt_in += dli * (-nd[f] / h);
      dt_out += dlo * (-nd[f] / h);
      atomicAdd(grad_offsets + 4 * t + f, (dli + dlo) / h);
      for (int c = 0; c < 3; ++c) atomicAdd(grad_normals + 12 * t + 3 * f + c, -(dli * xin[c] + dlo * xout[c]) / h);
      atomicAdd(grad_heights + 4 * t + f, -(dli * s->lin[f] + dlo * s->lout[f]) / h);
    }
  }
  if (!clamped) {
    float gb = dt_in / nd[entry];
    atomicAdd(grad_offsets + 4 * t + entry, gb);
    for (int c = 0; c < 3; ++c) atomicAdd(grad_normals + 12 * t + 3 * entry + c, -gb * xin[c]);
  }
  float gb = dt_out / nd[exit_];
  atomicAdd(grad_offsets + 4 * t + exit_, gb);
  for (int c = 0; c < 3; ++c) atomicAdd(grad_normals + 12 * t + 3 * exit_ + c, -gb * xout[c]);
}

// prefix_mode: how "behind" = C - (contributions up to k) is formed. 0: float, with C the forward's image (stage 1);
// 1: the prefix summed with Kahan's compensation, C still the forward's; 2: C recomputed in double in a first pass
// over the pixel's run, and the prefix and the transmittance in double, so the difference loses nothing when the
// pixel is opaque (C and the prefix both near the pixel's colour, behind near 0).
__global__ void backward_kernel(int64_t P, const int64_t* __restrict__ starts, const int* __restrict__ tet,
                                const float* __restrict__ t_in, const float* __restrict__ length,
                                const float* __restrict__ sigma, const float* __restrict__ rgb, bool corner,
                                const float* __restrict__ normals, const float* __restrict__ offsets,
                                const float* __restrict__ heights, float ox, float oy, float oz,
                                const float* __restrict__ dirs, int64_t pix0, const float* __restrict__ image,
                                const float* __restrict__ grad_image, float* __restrict__ grad_sigma,
                                float* __restrict__ grad_rgb, bool geom, float* __restrict__ grad_normals,
                                float* __restrict__ grad_offsets, float* __restrict__ grad_heights,
                                float background, int prefix_mode) {
  int64_t p = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (p >= P) return;
  float g[3] = {grad_image[3 * p], grad_image[3 * p + 1], grad_image[3 * p + 2]};
  if (g[0] == 0.f && g[1] == 0.f && g[2] == 0.f) return;
  const float* d = dirs + 3 * (pix0 + p);
  float C[3] = {image[3 * p], image[3 * p + 1], image[3 * p + 2]};
  double C64[3] = {0.0, 0.0, 0.0};
  Seg s;
  if (prefix_mode == 2) {
    double lt = 0.0;
    for (int64_t k = starts[p]; k < starts[p + 1]; ++k) {
      int64_t t = tet[k];
      float tau = sigma[t] * length[k];
      seg_colour(&s, corner, t, tau, t_in[k], length[k], rgb, normals, offsets, heights, ox, oy, oz, d);
      double T = exp(-lt);
      for (int c = 0; c < 3; ++c) C64[c] += T * (double)s.own[c];
      lt += (double)tau;
    }
    for (int c = 0; c < 3; ++c) C64[c] += (double)background * exp(-lt);
  }
  float logT = 0.f, prefix[3] = {0.f, 0.f, 0.f}, comp[3] = {0.f, 0.f, 0.f};
  double logT64 = 0.0, prefix64[3] = {0.0, 0.0, 0.0};
  for (int64_t k = starts[p]; k < starts[p + 1]; ++k) {
    int64_t t = tet[k];
    float len = length[k];
    float tau = sigma[t] * len;
    float T = prefix_mode == 2 ? (float)exp(-logT64) : expf(-logT);
    seg_colour(&s, corner, t, tau, t_in[k], len, rgb, normals, offsets, heights, ox, oy, oz, d);
    float dtau = 0.f;
    for (int c = 0; c < 3; ++c) {
      float behind;  // everything behind k, the background included
      if (prefix_mode == 2) {
        prefix64[c] += exp(-logT64) * (double)s.own[c];
        behind = (float)(C64[c] - prefix64[c]);
      } else if (prefix_mode == 1) {
        float y = T * s.own[c] - comp[c];
        float sum = prefix[c] + y;
        comp[c] = (sum - prefix[c]) - y;
        prefix[c] = sum;
        behind = C[c] - prefix[c];
      } else {
        prefix[c] += T * s.own[c];
        behind = C[c] - prefix[c];
      }
      dtau += g[c] * (T * s.down[c] - behind);
    }
    atomicAdd(grad_sigma + t, dtau * len);
    if (!corner) {
      float w = T * s.alpha;
      for (int c = 0; c < 3; ++c) atomicAdd(grad_rgb + 3 * t + c, w * g[c]);
    } else {
      for (int f = 0; f < 4; ++f) {
        float w = T * (s.a_b * s.lin[f] + s.b * s.lout[f]);
        for (int c = 0; c < 3; ++c) atomicAdd(grad_rgb + 12 * t + 3 * f + c, w * g[c]);
      }
    }
    if (geom) plane_grads(&s, corner, t, dtau * sigma[t], T, g, t_in[k], len, rgb, normals, offsets, heights, ox,
                          oy, oz, d, grad_normals, grad_offsets, grad_heights);
    logT += tau;
    logT64 += (double)tau;
  }
}

int blocks_for(int64_t n) {
  int64_t b = (n + kThreads - 1) / kThreads;
  return (int)std::min<int64_t>(std::max<int64_t>(b, 1), 65535LL * 16);
}

}  // namespace

std::vector<torch::Tensor> find_hits(torch::Tensor normals, torch::Tensor offsets, torch::Tensor origin,
                                     torch::Tensor dirs, torch::Tensor x0, torch::Tensor width, torch::Tensor y0,
                                     torch::Tensor cand, int64_t row0, int64_t W) {
  CHECK_INPUT(normals, torch::kFloat32);
  CHECK_INPUT(offsets, torch::kFloat32);
  CHECK_INPUT(dirs, torch::kFloat32);
  CHECK_INPUT(x0, torch::kInt64);
  CHECK_INPUT(width, torch::kInt64);
  CHECK_INPUT(y0, torch::kInt64);
  CHECK_INPUT(cand, torch::kInt64);
  const at::cuda::OptionalCUDAGuard guard(normals.device());
  auto o = origin.to(torch::kCPU, torch::kFloat32);
  float ox = o[0].item<float>(), oy = o[1].item<float>(), oz = o[2].item<float>();
  int64_t T = normals.size(0);
  int64_t total = cand[T].item<int64_t>();
  auto dev = normals.options();
  auto counter = torch::zeros({1}, dev.dtype(torch::kInt32));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (total == 0) {
    return {torch::empty({0}, dev.dtype(torch::kInt64)), torch::empty({0}, dev.dtype(torch::kInt32)),
            torch::empty({0}, dev), torch::empty({0}, dev)};
  }
  int blocks = blocks_for(total);
  hits_kernel<<<blocks, kThreads, 0, stream>>>(normals.data_ptr<float>(), offsets.data_ptr<float>(), ox, oy, oz,
                                               dirs.data_ptr<float>(), x0.data_ptr<int64_t>(),
                                               width.data_ptr<int64_t>(), y0.data_ptr<int64_t>(),
                                               cand.data_ptr<int64_t>(), T, total, row0, W, counter.data_ptr<int>(),
                                               nullptr, nullptr, nullptr, nullptr, false);
  int64_t n = counter.item<int>();
  auto pix = torch::empty({n}, dev.dtype(torch::kInt64));
  auto tet = torch::empty({n}, dev.dtype(torch::kInt32));
  auto tin = torch::empty({n}, dev);
  auto len = torch::empty({n}, dev);
  counter.zero_();
  hits_kernel<<<blocks, kThreads, 0, stream>>>(normals.data_ptr<float>(), offsets.data_ptr<float>(), ox, oy, oz,
                                               dirs.data_ptr<float>(), x0.data_ptr<int64_t>(),
                                               width.data_ptr<int64_t>(), y0.data_ptr<int64_t>(),
                                               cand.data_ptr<int64_t>(), T, total, row0, W, counter.data_ptr<int>(),
                                               pix.data_ptr<int64_t>(), tet.data_ptr<int>(), tin.data_ptr<float>(),
                                               len.data_ptr<float>(), true);
  TORCH_CHECK(counter.item<int>() == n, "find_hits: the two passes disagree");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {pix, tet, tin, len};
}

static void check_composite(const torch::Tensor& starts, const torch::Tensor& tet, const torch::Tensor& t_in,
                            const torch::Tensor& length, const torch::Tensor& sigma, const torch::Tensor& rgb,
                            const torch::Tensor& normals, const torch::Tensor& offsets, const torch::Tensor& heights,
                            const torch::Tensor& dirs) {
  CHECK_INPUT(starts, torch::kInt64);
  CHECK_INPUT(tet, torch::kInt32);
  CHECK_INPUT(t_in, torch::kFloat32);
  CHECK_INPUT(length, torch::kFloat32);
  CHECK_INPUT(sigma, torch::kFloat32);
  CHECK_INPUT(rgb, torch::kFloat32);
  CHECK_INPUT(normals, torch::kFloat32);
  CHECK_INPUT(offsets, torch::kFloat32);
  CHECK_INPUT(heights, torch::kFloat32);
  CHECK_INPUT(dirs, torch::kFloat32);
  TORCH_CHECK(rgb.dim() == 2 || rgb.dim() == 3, "rgb is [T, 3] or [T, 4, 3]");
}

torch::Tensor composite_forward(torch::Tensor starts, torch::Tensor tet, torch::Tensor t_in, torch::Tensor length,
                                torch::Tensor sigma, torch::Tensor rgb, torch::Tensor normals, torch::Tensor offsets,
                                torch::Tensor heights, torch::Tensor origin, torch::Tensor dirs, int64_t pix0,
                                double background) {
  check_composite(starts, tet, t_in, length, sigma, rgb, normals, offsets, heights, dirs);
  const at::cuda::OptionalCUDAGuard guard(sigma.device());
  auto o = origin.to(torch::kCPU, torch::kFloat32);
  int64_t P = starts.size(0) - 1;
  auto out = torch::empty({P, 3}, sigma.options());
  if (P == 0) return out;
  forward_kernel<<<blocks_for(P), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      P, starts.data_ptr<int64_t>(), tet.data_ptr<int>(), t_in.data_ptr<float>(), length.data_ptr<float>(),
      sigma.data_ptr<float>(), rgb.data_ptr<float>(), rgb.dim() == 3, normals.data_ptr<float>(),
      offsets.data_ptr<float>(), heights.data_ptr<float>(), o[0].item<float>(), o[1].item<float>(),
      o[2].item<float>(), dirs.data_ptr<float>(), pix0, (float)background, out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

void composite_backward(torch::Tensor starts, torch::Tensor tet, torch::Tensor t_in, torch::Tensor length,
                        torch::Tensor sigma, torch::Tensor rgb, torch::Tensor normals, torch::Tensor offsets,
                        torch::Tensor heights, torch::Tensor origin, torch::Tensor dirs, int64_t pix0,
                        torch::Tensor image, torch::Tensor grad_image, torch::Tensor grad_sigma,
                        torch::Tensor grad_rgb, torch::Tensor grad_normals, torch::Tensor grad_offsets,
                        torch::Tensor grad_heights, bool geom, double background, int64_t prefix_mode) {
  check_composite(starts, tet, t_in, length, sigma, rgb, normals, offsets, heights, dirs);
  CHECK_INPUT(image, torch::kFloat32);
  CHECK_INPUT(grad_image, torch::kFloat32);
  CHECK_INPUT(grad_sigma, torch::kFloat32);
  CHECK_INPUT(grad_rgb, torch::kFloat32);
  TORCH_CHECK(grad_rgb.sizes() == rgb.sizes() && grad_sigma.sizes() == sigma.sizes(), "gradient shapes");
  if (geom) {
    CHECK_INPUT(grad_normals, torch::kFloat32);
    CHECK_INPUT(grad_offsets, torch::kFloat32);
    CHECK_INPUT(grad_heights, torch::kFloat32);
    TORCH_CHECK(grad_normals.sizes() == normals.sizes() && grad_offsets.sizes() == offsets.sizes() &&
                    grad_heights.sizes() == heights.sizes(), "plane gradient shapes");
  }
  TORCH_CHECK(prefix_mode >= 0 && prefix_mode <= 2, "prefix_mode is 0 (float), 1 (kahan) or 2 (double)");
  const at::cuda::OptionalCUDAGuard guard(sigma.device());
  auto o = origin.to(torch::kCPU, torch::kFloat32);
  int64_t P = starts.size(0) - 1;
  if (P == 0) return;
  backward_kernel<<<blocks_for(P), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      P, starts.data_ptr<int64_t>(), tet.data_ptr<int>(), t_in.data_ptr<float>(), length.data_ptr<float>(),
      sigma.data_ptr<float>(), rgb.data_ptr<float>(), rgb.dim() == 3, normals.data_ptr<float>(),
      offsets.data_ptr<float>(), heights.data_ptr<float>(), o[0].item<float>(), o[1].item<float>(),
      o[2].item<float>(), dirs.data_ptr<float>(), pix0, image.data_ptr<float>(), grad_image.data_ptr<float>(),
      grad_sigma.data_ptr<float>(), grad_rgb.data_ptr<float>(), geom,
      geom ? grad_normals.data_ptr<float>() : nullptr, geom ? grad_offsets.data_ptr<float>() : nullptr,
      geom ? grad_heights.data_ptr<float>() : nullptr, (float)background, (int)prefix_mode);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
