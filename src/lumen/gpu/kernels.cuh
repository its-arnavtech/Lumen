// Render kernels, compiled once per variant. The including file defines
// LUMEN_KERNEL_NS, LUMEN_KERNEL_BOUNDS and LUMEN_KERNEL_MAX_THREADS (and, for
// the simple variant, LUMEN_GPU_SIMPLE_LOADS) before including this file.
#include "lumen/gpu/kernels.h"

namespace lumen {
namespace gpu {
namespace LUMEN_KERNEL_NS {
namespace {

__global__ void LUMEN_KERNEL_BOUNDS render_kernel(SceneView scene, RenderSettings s, uint32_t first, uint32_t count,
                                                  Accum acc, unsigned long long* ray_counter) {
  const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= s.width || py >= s.height) return;
  const size_t i = static_cast<size_t>(py) * s.width + px;

  Vec3 sum(acc.beauty[3 * i], acc.beauty[3 * i + 1], acc.beauty[3 * i + 2]);
  Vec3 albedo(acc.albedo[3 * i], acc.albedo[3 * i + 1], acc.albedo[3 * i + 2]);
  Vec3 normal(acc.normal[3 * i], acc.normal[3 * i + 1], acc.normal[3 * i + 2]);
  float depth = acc.depth[i];
  uint32_t rays = 0;
  for (uint32_t k = first; k < first + count; ++k) {
    Aov aov;
    const PathResult r = trace_path(scene, s, px, py, s.sample_offset + k, &aov);
    sum += r.radiance;
    albedo += aov.albedo;
    normal += aov.normal;
    depth += aov.depth;
    rays += r.rays;
  }
  acc.beauty[3 * i] = sum.x;
  acc.beauty[3 * i + 1] = sum.y;
  acc.beauty[3 * i + 2] = sum.z;
  acc.albedo[3 * i] = albedo.x;
  acc.albedo[3 * i + 1] = albedo.y;
  acc.albedo[3 * i + 2] = albedo.z;
  acc.normal[3 * i] = normal.x;
  acc.normal[3 * i + 1] = normal.y;
  acc.normal[3 * i + 2] = normal.z;
  acc.depth[i] = depth;
  atomicAdd(ray_counter, static_cast<unsigned long long>(rays));
}

__global__ void LUMEN_KERNEL_BOUNDS aov_kernel(SceneView scene, RenderSettings s, uint32_t first, uint32_t count,
                                               Accum acc) {
  const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= s.width || py >= s.height) return;
  const size_t i = static_cast<size_t>(py) * s.width + px;
  Vec3 albedo(acc.albedo[3 * i], acc.albedo[3 * i + 1], acc.albedo[3 * i + 2]);
  Vec3 normal(acc.normal[3 * i], acc.normal[3 * i + 1], acc.normal[3 * i + 2]);
  float depth = acc.depth[i];
  for (uint32_t k = first; k < first + count; ++k) {
    const Aov aov = trace_aov(scene, s, px, py, s.sample_offset + k);
    albedo += aov.albedo;
    normal += aov.normal;
    depth += aov.depth;
  }
  acc.albedo[3 * i] = albedo.x;
  acc.albedo[3 * i + 1] = albedo.y;
  acc.albedo[3 * i + 2] = albedo.z;
  acc.normal[3 * i] = normal.x;
  acc.normal[3 * i + 1] = normal.y;
  acc.normal[3 * i + 2] = normal.z;
  acc.depth[i] = depth;
}

void launch_render(dim3 grid, dim3 block, const SceneView& scene, const RenderSettings& s, uint32_t first,
                   uint32_t count, const Accum& acc, unsigned long long* rays) {
  render_kernel<<<grid, block>>>(scene, s, first, count, acc, rays);
}

void launch_aov(dim3 grid, dim3 block, const SceneView& scene, const RenderSettings& s, uint32_t first, uint32_t count,
                const Accum& acc) {
  aov_kernel<<<grid, block>>>(scene, s, first, count, acc);
}

}  // namespace

KernelVariant variant() {
  return KernelVariant{&launch_render, &launch_aov, reinterpret_cast<const void*>(&render_kernel),
                       LUMEN_KERNEL_MAX_THREADS};
}

}  // namespace LUMEN_KERNEL_NS
}  // namespace gpu
}  // namespace lumen
