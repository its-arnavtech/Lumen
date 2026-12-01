// Learned denoiser on the GPU: the U-Net from python/src/lumen run by hand-written CUDA kernels
// (fp16 tensor-core convolutions with fp32 accumulation). Plain C++ interface: no CUDA headers.
//
// Numerically it follows denoise::denoise_cpu (the fp32 reference) up to fp16 rounding of the
// activations; tests/test_denoise_gpu.cpp holds the tolerance.
#pragma once

#include <memory>
#include <vector>

#include "lumen/denoise/denoise_cpu.h"
#include "lumen/denoise/weights.h"
#include "lumen/render/framebuffer.h"

namespace lumen {
namespace gpu {

class Denoiser {
 public:
  explicit Denoiser(const denoise::Network& net);
  ~Denoiser();
  Denoiser(const Denoiser&) = delete;
  Denoiser& operator=(const Denoiser&) = delete;

  // Uploads in.beauty/albedo/normal/depth, denoises, downloads width*height*3 floats to out_rgb.
  // stats.milliseconds is device time (CUDA events) from feature preparation to the decoded output,
  // excluding the host<->device copies; stats.peak_bytes is the device memory the denoiser holds.
  denoise::DenoiseStats denoise(const Framebuffer& in, std::vector<float>& out_rgb);

  // Times `repeats` denoises of the frame already uploaded by the last denoise() call, after
  // `warmup` untimed ones (same timing definition as denoise()). Returns one entry per repeat.
  std::vector<double> benchmark(int warmup, int repeats);

  const denoise::Network& network() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gpu
}  // namespace lumen
