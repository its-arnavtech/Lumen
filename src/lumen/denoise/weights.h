// Learned denoiser (FR-9) in native code: the U-Net trained by python/src/lumen, loaded from a
// Lumen weight file (.lwt, written by `lumen-export-weights`). Shared by the CPU reference
// (denoise_cpu.h) and the CUDA kernels (gpu/denoise_gpu.h).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace lumen {
namespace denoise {

// One convolution: weight [out][in][k][k] (PyTorch layout), bias [out].
struct Conv {
  std::string name;
  int out = 0, in = 0, k = 0;
  std::vector<float> weight;
  std::vector<float> bias;
  float w(int o, int i, int ky, int kx) const {
    return weight[((static_cast<size_t>(o) * in + i) * k + ky) * k + kx];
  }
};

// Network shape, input/output encodings and weights. Field meanings match the checkpoint config of
// the Python package; see python/src/lumen/features.py and infer.py.
struct Network {
  int input_channels = 7;
  int base_width = 32;
  int depth = 4;            // levels; spatial stride = 2^(depth-1)
  float leaky_slope = 0.1f;
  bool use_normal = true;
  bool use_depth = true;
  bool demodulate = true;
  float albedo_eps = 1e-3f;
  float firefly_clamp = 10.f;
  bool log1p_input = false;      // input_transform == "log1p"
  bool depth_normalize = false;  // depth / frame max
  // Convolutions in execution order: inc (2), each down level (2 each), each up level (2 each), outc.
  std::vector<Conv> convs;
  std::string source;  // provenance line for logs (checkpoint, epoch, commit)

  int stride() const { return 1 << (depth - 1); }
  int width(int level) const { return base_width << level; }
  int64_t parameter_count() const;
};

// log1p decode cap, as python/src/lumen/features.py LOG_OUTPUT_MAX.
constexpr float kLogOutputMax = 10.5f;

// Loads a .lwt file. Throws std::runtime_error with the path and the problem.
Network load_weights(const std::string& path);

// Per-pixel network input for pixel i of a frame (the feature channels before padding), shared by
// the CPU reference; the GPU kernel implements the same arithmetic. depth_scale is the frame's
// largest depth when depth_normalize is on (else 1).
int feature_count(const Network& net);
void pixel_features(const Network& net, const float* beauty, const float* albedo, const float* normal,
                    const float* depth, size_t i, float depth_scale, float* out);
// Network output (3 channels, encoded) -> final radiance for pixel i.
void decode_pixel(const Network& net, const float* encoded, const float* albedo, size_t i, float* rgb);

}  // namespace denoise
}  // namespace lumen
