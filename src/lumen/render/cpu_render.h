// Multithreaded CPU back end (FR-3): the correctness oracle and the CPU side of
// the CPU-vs-GPU benchmarks.
//
// It runs the same shared-core integrator as the serial host renderer
// (host_render.h) and only changes how pixels are scheduled: the image is cut
// into square tiles that threads pick up dynamically (OpenMP when the build
// has it, std::thread otherwise). Because every random number is a hash of
// (pixel, sample, seed, dimension) and each pixel sums its samples in sample
// order, the output is bit-identical to render_host() for any thread count.
//
// Not hand-vectorized (PDD D2 note): the speedup over one thread is thread
// level only, and the CPU-vs-GPU ratio in the report must say so.
#pragma once

#include <functional>

#include "lumen/core/integrator.h"
#include "lumen/render/framebuffer.h"

namespace lumen {

struct CpuOptions {
  int threads = 0;  // 0 = every hardware thread; 1 = the single-thread benchmark
  int tile = 16;    // tile edge in pixels
  // Called with the finished fraction in (0, 1], at most about once per percent.
  // Calls are serialized but may come from any worker thread.
  std::function<void(double)> progress;
};

// Beauty (mean of s.spp samples) plus AOVs, like render_host().
RenderStats render_cpu(const SceneView& scene, const RenderSettings& s, Framebuffer& out,
                       const CpuOptions& options = {});

// AOVs only, like render_aov_host().
RenderStats render_aov_cpu(const SceneView& scene, const RenderSettings& s, Framebuffer& out,
                           const CpuOptions& options = {});

// Threads render_cpu() uses for options.threads == 0.
int cpu_default_threads();

// "openmp" or "std::thread": which scheduler this build uses.
const char* cpu_threading_backend();

}  // namespace lumen
