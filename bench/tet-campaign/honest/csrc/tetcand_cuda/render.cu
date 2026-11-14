// The honest candidate's kernels: a tiled forward and backward for the "tet" layout.
//
// One block per 16 x 16 tile of pixels, one thread per pixel. tetcand/__init__.py lists, per tile, the
// tets on the mesh's hull whose screen box covers it. A thread finds the first of them its ray meets
// (the camera is outside the hull, which is convex, so the ray enters there) and walks the mesh from
// tet to neighbouring tet across the face the ray leaves by, until it leaves the hull. The walk meets
// the tets in the order the ray does, so the segments are front to back by construction, and they
// cover the ray without gaps (Walk).
//
// The backward pass walks each ray again, front to back, in double: with C the pixel's colour (from the
// forward pass, in double), the light behind segment k is C less what the segments up to k gave.
//
// Written to be correct and readable, not fast (decision 11): nothing is staged, cached or tuned.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int TILE = 16;  // tetcand.TILE
constexpr int THREADS = TILE * TILE;

// The mesh for one camera. Per tet: outward unit normals [4][3] and room[4] = b - n . o (face i is
// opposite vertex i; the inside is n . x <= b), neighbours[4] across those faces (-1 on the hull),
// sigma, and RGB.
struct Mesh {
  const float* normals;
  const float* room;
  const int* neighbors;
  const float* sigma;
  const float* rgb;
  int tets;
};

struct Ray {
  float dx, dy, dz;
};

__device__ float facing(const Mesh& m, int tet, int f, const Ray& r) {
  const float* n = m.normals + (tet * 4 + f) * 3;
  return n[0] * r.dx + n[1] * r.dy + n[2] * r.dz;
}

// The ray o + t d (t >= 0) inside the tet: t in [t_in, t_in + length], as the reference's segments()
// finds it: a face with n . d < 0 bounds t from below, one with n . d > 0 from above, and a face
// parallel to the ray with the origin outside it misses.
__device__ bool segment(const Mesh& m, int tet, const Ray& r, float& t_in, float& length) {
  float lo = 0.0f, hi = INFINITY;
  for (int f = 0; f < 4; ++f) {
    float nd = facing(m, tet, f, r), room = m.room[tet * 4 + f];
    if (nd < 0.0f) {
      lo = fmaxf(lo, room / nd);
    } else if (nd > 0.0f) {
      hi = fminf(hi, room / nd);
    } else if (room < 0.0f) {
      return false;
    }
  }
  t_in = lo;
  length = hi - lo;
  return hi > lo;
}

// The face the ray leaves the tet by, and where (t_exit): of the faces it moves towards (n . d > 0),
// the one it reaches first, the lowest-numbered on a tie; never the face it came in by. -1 if there is
// none.
__device__ int exit_face(const Mesh& m, int tet, int entered, const Ray& r, float& t_exit) {
  int best = -1;
  float best_t = INFINITY;
  for (int f = 0; f < 4; ++f) {
    if (f == entered) continue;
    float nd = facing(m, tet, f, r);
    if (nd <= 0.0f) continue;
    float t = m.room[tet * 4 + f] / nd;
    if (best < 0 || t < best_t) {
      best = f;
      best_t = t;
    }
  }
  t_exit = best_t;
  return best;
}

// What can go wrong on a walk; each is counted, and the render raises (tetcand.Composite).
enum Fault {
  NONE = -1,
  CAPPED = 0,     // more steps than there are tets: the walk went round in a cycle
  STUCK = 1,      // a tet with no face to leave by but the one the walk came in by
  REENTERED = 2,  // after the walk left the hull, the ray meets a hull tet again (the hull is convex)
  FAULTS = 3
};

// One ray's walk through the mesh. next() gives the tets in the order the ray meets them, each with
// the ray's length in it, and stops where the ray leaves the hull by a face with no neighbour, or at a
// fault. Inside the walk a segment starts where the last one ended, and ends where the ray reaches the
// tet's exit face (never before it started), so the segments cover the ray without a gap or an
// overlap. Only the first tet's entry is found from all four of its planes, as the reference's
// segments() finds every one; on a ray in the plane of a face, that face's bound, room / (n . d) with
// n . d about 0, is rounding, and a walk that used it could skip part of the ray.
struct Walk {
  int at;       // the tet the walk is in, or -1 once it has stopped
  int entered;  // the face of `at` it came in by, or -1
  int steps;
  float t;      // where the ray is: its entry into `at`
  Fault fault;

  static __device__ Walk start(const Mesh& m, const Ray& r, const int* listed, int64_t begin, int64_t end) {
    // The first tet the ray meets is on the hull: the listed tet with the smallest entry.
    Walk w{-1, -1, 0, INFINITY, NONE};
    for (int64_t i = begin; i < end; ++i) {
      float t_in, length;
      if (segment(m, listed[i], r, t_in, length) && t_in < w.t) {
        w.t = t_in;
        w.at = listed[i];
      }
    }
    return w;
  }

  __device__ bool next(const Mesh& m, const Ray& r, int& tet, float& length) {
    if (at < 0) return false;
    if (steps >= m.tets) {
      fault = CAPPED;
      at = -1;
      return false;
    }
    tet = at;
    ++steps;
    float t_exit;
    int f = exit_face(m, tet, entered, r, t_exit);
    if (f < 0) {
      fault = STUCK;
      at = -1;
      length = 0.0f;
      return true;
    }
    t_exit = fmaxf(t_exit, t);
    length = t_exit - t;
    t = t_exit;
    at = m.neighbors[tet * 4 + f];
    entered = -1;
    for (int g = 0; at >= 0 && g < 4; ++g) {
      if (m.neighbors[at * 4 + g] == tet) entered = g;
    }
    return true;
  }

  // After a walk that left the hull: whether the ray meets a listed hull tet again, beyond rounding,
  // after it left. It cannot, the hull being convex; this checks it.
  __device__ bool reenters(const Mesh& m, const Ray& r, const int* listed, int64_t begin, int64_t end) const {
    if (steps == 0 || fault != NONE) return false;
    float slack = 1e-4f * t;
    for (int64_t i = begin; i < end; ++i) {
      float t_in, length;
      if (segment(m, listed[i], r, t_in, length) && t_in > t + slack && length > slack) return true;
    }
    return false;
  }

  __device__ void report(const Mesh& m, const Ray& r, const int* listed, int64_t begin, int64_t end,
                         int* faults) const {
    if (fault != NONE) {
      atomicAdd(&faults[fault], 1);
    } else if (reenters(m, r, listed, begin, end)) {
      atomicAdd(&faults[REENTERED], 1);
    }
  }
};

struct Pixel {
  int index;
  bool inside;
};

__device__ Pixel pixel_of(int width, int height) {
  int tiles_x = (width + TILE - 1) / TILE;
  int col = (blockIdx.x % tiles_x) * TILE + threadIdx.x % TILE;
  int row = (blockIdx.x / tiles_x) * TILE + threadIdx.x / TILE;
  return {row * width + col, col < width && row < height};
}

__device__ Ray ray_of(const float* dirs, int pixel) {
  return {dirs[pixel * 3 + 0], dirs[pixel * 3 + 1], dirs[pixel * 3 + 2]};
}

__global__ void forward_kernel(Mesh m, const float* dirs, const int* listed, const int64_t* tile_start, int width,
                               int height, double background, float* image, double* color_out, int* faults) {
  Pixel p = pixel_of(width, height);
  if (!p.inside) return;
  Ray r = ray_of(dirs, p.index);
  Walk w = Walk::start(m, r, listed, tile_start[blockIdx.x], tile_start[blockIdx.x + 1]);
  double depth = 0.0;  // the optical depth in front of the next segment: T = exp(-depth)
  double color[3] = {0.0, 0.0, 0.0};
  int tet;
  float length;
  while (w.next(m, r, tet, length)) {
    if (length <= 0.0f) continue;
    float tau = m.sigma[tet] * length;
    double weight = exp(-depth) * -expm1(static_cast<double>(-tau));
    for (int c = 0; c < 3; ++c) color[c] += weight * m.rgb[tet * 3 + c];
    depth += tau;
  }
  w.report(m, r, listed, tile_start[blockIdx.x], tile_start[blockIdx.x + 1], faults);
  for (int c = 0; c < 3; ++c) {
    color[c] += background * exp(-depth);
    color_out[p.index * 3 + c] = color[c];
    image[p.index * 3 + c] = static_cast<float>(color[c]);
  }
}

// For a loss L with dL/dimage = g. With T_k the transmittance in front of segment k, a_k = 1 - exp(-tau_k)
// and S_k the light behind it (the segments after k, and the background through what is left):
//   dC/dc_k = T_k a_k,   dC/dtau_k = T_{k+1} c_k - S_k,   tau_k = sigma_k length_k,
// and g . S_k = g . C - (g . the light of segments up to k), all in double.
__global__ void backward_kernel(Mesh m, const float* dirs, const int* listed, const int64_t* tile_start, int width,
                                int height, const double* color_in, const float* grad_image, float* grad_sigma,
                                float* grad_rgb, int* faults) {
  Pixel p = pixel_of(width, height);
  if (!p.inside) return;
  Ray r = ray_of(dirs, p.index);
  double g[3], total = 0.0;
  for (int c = 0; c < 3; ++c) {
    g[c] = grad_image[p.index * 3 + c];
    total += g[c] * color_in[p.index * 3 + c];
  }
  Walk w = Walk::start(m, r, listed, tile_start[blockIdx.x], tile_start[blockIdx.x + 1]);
  double depth = 0.0, so_far = 0.0;
  int tet;
  float length;
  while (w.next(m, r, tet, length)) {
    if (length <= 0.0f) continue;
    float tau = m.sigma[tet] * length;
    double front = exp(-depth), behind = exp(-(depth + tau));
    double weight = front * -expm1(static_cast<double>(-tau));
    double gc = 0.0;
    for (int c = 0; c < 3; ++c) gc += g[c] * m.rgb[tet * 3 + c];
    so_far += weight * gc;
    atomicAdd(&grad_sigma[tet], static_cast<float>(length * (behind * gc - (total - so_far))));
    for (int c = 0; c < 3; ++c) atomicAdd(&grad_rgb[tet * 3 + c], static_cast<float>(g[c] * weight));
    depth += tau;
  }
  w.report(m, r, listed, tile_start[blockIdx.x], tile_start[blockIdx.x + 1], faults);
}

void check(const torch::Tensor& t, at::ScalarType dtype, int64_t numel, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be on the card");
  TORCH_CHECK(t.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(numel < 0 || t.numel() == numel, name, " has the wrong size");
}

Mesh mesh_of(const torch::Tensor& normals, const torch::Tensor& room, const torch::Tensor& neighbors,
             const torch::Tensor& sigma, const torch::Tensor& rgb) {
  int64_t tets = sigma.numel();
  check(sigma, torch::kFloat32, tets, "sigma");
  check(normals, torch::kFloat32, tets * 12, "normals");
  check(room, torch::kFloat32, tets * 4, "room");
  check(neighbors, torch::kInt32, tets * 4, "neighbors");
  check(rgb, torch::kFloat32, tets * 3, "rgb");
  return {normals.data_ptr<float>(), room.data_ptr<float>(), neighbors.data_ptr<int>(), sigma.data_ptr<float>(),
          rgb.data_ptr<float>(), static_cast<int>(tets)};
}

int tiles_of(const torch::Tensor& dirs, const torch::Tensor& listed, const torch::Tensor& tile_start, int64_t width,
             int64_t height) {
  check(dirs, torch::kFloat32, width * height * 3, "dirs");
  check(listed, torch::kInt32, -1, "listed");
  int64_t tiles = ((width + TILE - 1) / TILE) * ((height + TILE - 1) / TILE);
  check(tile_start, torch::kInt64, tiles + 1, "tile_start");
  return static_cast<int>(tiles);
}

std::vector<torch::Tensor> forward(torch::Tensor normals, torch::Tensor room, torch::Tensor neighbors,
                                   torch::Tensor sigma, torch::Tensor rgb, torch::Tensor dirs, torch::Tensor listed,
                                   torch::Tensor tile_start, int64_t width, int64_t height, double background) {
  Mesh m = mesh_of(normals, room, neighbors, sigma, rgb);
  int tiles = tiles_of(dirs, listed, tile_start, width, height);
  auto image = torch::empty({height * width, 3}, sigma.options());
  auto color = torch::empty({height * width, 3}, sigma.options().dtype(torch::kFloat64));
  auto faults = torch::zeros({static_cast<int64_t>(FAULTS)}, sigma.options().dtype(torch::kInt32));
  if (tiles > 0) {
    forward_kernel<<<tiles, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        m, dirs.data_ptr<float>(), listed.data_ptr<int>(), tile_start.data_ptr<int64_t>(), static_cast<int>(width),
        static_cast<int>(height), background, image.data_ptr<float>(), color.data_ptr<double>(),
        faults.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {image, color, faults};
}

std::vector<torch::Tensor> backward(torch::Tensor normals, torch::Tensor room, torch::Tensor neighbors,
                                    torch::Tensor sigma, torch::Tensor rgb, torch::Tensor dirs, torch::Tensor listed,
                                    torch::Tensor tile_start, int64_t width, int64_t height, torch::Tensor color,
                                    torch::Tensor grad_image) {
  Mesh m = mesh_of(normals, room, neighbors, sigma, rgb);
  int tiles = tiles_of(dirs, listed, tile_start, width, height);
  check(color, torch::kFloat64, width * height * 3, "color");
  check(grad_image, torch::kFloat32, width * height * 3, "grad_image");
  auto grad_sigma = torch::zeros_like(sigma);
  auto grad_rgb = torch::zeros_like(rgb);
  auto faults = torch::zeros({static_cast<int64_t>(FAULTS)}, sigma.options().dtype(torch::kInt32));
  if (tiles > 0) {
    backward_kernel<<<tiles, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        m, dirs.data_ptr<float>(), listed.data_ptr<int>(), tile_start.data_ptr<int64_t>(), static_cast<int>(width),
        static_cast<int>(height), color.data_ptr<double>(), grad_image.data_ptr<float>(),
        grad_sigma.data_ptr<float>(), grad_rgb.data_ptr<float>(), faults.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {grad_sigma, grad_rgb, faults};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &forward, "Walk each pixel's ray through the mesh: (image [H*W, 3], its colour in double, fault counts [3])");
  m.def("backward", &backward, "Gradients of the image in sigma [T] and rgb [T, 3], and fault counts [3]");
}
