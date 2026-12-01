// Launch interface shared by the two compiled variants of the render kernels.
//
// kernels.cuh is compiled twice (PDD R2: keep a simple kernel alongside the
// optimized one):
//   tuned  (gpu_kernels_tuned.cu):  read-only vector loads, __launch_bounds__(128, 8)
//   simple (gpu_kernels_simple.cu): plain loads, no register cap (the pre-#27 kernel)
#pragma once

#include <cuda_runtime.h>

#include "lumen/core/integrator.h"

namespace lumen {
namespace gpu {

// Per-pixel running sums. Samples are added in sample order, like the host.
struct Accum {
  float* beauty;  // 3 floats per pixel
  float* albedo;
  float* normal;
  float* depth;   // 1 float per pixel
};

struct KernelVariant {
  void (*launch_render)(dim3, dim3, const SceneView&, const RenderSettings&, uint32_t, uint32_t, const Accum&,
                        unsigned long long*);
  void (*launch_aov)(dim3, dim3, const SceneView&, const RenderSettings&, uint32_t, uint32_t, const Accum&);
  const void* render_symbol;  // for occupancy and attribute queries
  int max_block_threads;      // __launch_bounds__ limit
};

namespace tuned {
KernelVariant variant();
}
namespace simple {
KernelVariant variant();
}

}  // namespace gpu
}  // namespace lumen
