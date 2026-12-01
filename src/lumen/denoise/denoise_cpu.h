// Reference implementation of the learned denoiser on the CPU (fp32, multithreaded).
//
// It follows python/src/lumen/infer.py step for step (firefly clamp, albedo demodulation, input
// encoding, replicate padding to the network stride, U-Net, decode, remodulation) and is the oracle
// the CUDA kernels are tested against. It is also the fallback for machines without a GPU: correct,
// but seconds per 512x512 frame.
#pragma once

#include <vector>

#include "lumen/denoise/weights.h"
#include "lumen/render/framebuffer.h"

namespace lumen {
namespace denoise {

struct DenoiseStats {
  double milliseconds = 0.0;  // network + pre/post-processing (GPU: CUDA events, excluding host copies)
  size_t peak_bytes = 0;      // GPU: device memory held by the denoiser at its peak
};

// Denoises in.beauty using in.albedo/normal/depth. out_rgb receives width*height*3 floats.
// threads <= 0: all hardware threads.
DenoiseStats denoise_cpu(const Network& net, const Framebuffer& in, std::vector<float>& out_rgb, int threads = 0);

// Largest depth of a frame, 1e-6 at least (the normalisation the Python side uses).
float frame_depth_scale(const Framebuffer& in);

}  // namespace denoise
}  // namespace lumen
