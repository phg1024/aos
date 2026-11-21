// Bindings of the training renderer's kernels (tettrain.cu); trainer.py says what each does.
#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> find_hits(torch::Tensor normals, torch::Tensor offsets, torch::Tensor origin,
                                     torch::Tensor dirs, torch::Tensor x0, torch::Tensor width, torch::Tensor y0,
                                     torch::Tensor cand, int64_t row0, int64_t W);
torch::Tensor composite_forward(torch::Tensor starts, torch::Tensor tet, torch::Tensor t_in, torch::Tensor length,
                                torch::Tensor sigma, torch::Tensor rgb, torch::Tensor normals, torch::Tensor offsets,
                                torch::Tensor heights, torch::Tensor origin, torch::Tensor dirs, int64_t pix0,
                                double background);
void composite_backward(torch::Tensor starts, torch::Tensor tet, torch::Tensor t_in, torch::Tensor length,
                        torch::Tensor sigma, torch::Tensor rgb, torch::Tensor normals, torch::Tensor offsets,
                        torch::Tensor heights, torch::Tensor origin, torch::Tensor dirs, int64_t pix0,
                        torch::Tensor image, torch::Tensor grad_image, torch::Tensor grad_sigma,
                        torch::Tensor grad_rgb, torch::Tensor grad_normals, torch::Tensor grad_offsets,
                        torch::Tensor grad_heights, bool geom, double background, int64_t prefix_mode);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("find_hits", &find_hits, "a band's (pixel, tet) hits: local pixel, tet, entry, length");
  m.def("composite_forward", &composite_forward, "a band's pixels, front to back");
  m.def("composite_backward", &composite_backward, "a band's gradients to sigma, the colours and with geom the planes (accumulated)");
}
