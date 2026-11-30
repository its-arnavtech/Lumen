// Device-side checks for the shared core: the same headers compiled by nvcc
// must produce the same random numbers and intersections as on the host.
#include <cuda_runtime.h>

#include <vector>

#include "lumen/core/intersect.h"
#include "lumen/core/rng.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;

namespace {

__global__ void rng_kernel(float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Sampler s(static_cast<uint32_t>(i), 3u, 9u);
  out[2 * i] = s.next();
  out[2 * i + 1] = rand01(static_cast<uint32_t>(i), 7u, 2u);
}

__global__ void hit_kernel(SceneView scene, const Ray* rays, float* t_out, uint32_t* kind_out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Hit h;
  if (closest_hit(scene, rays[i], 1e-4f, kInfinity, h)) {
    t_out[i] = h.t;
    kind_out[i] = h.kind;
  } else {
    t_out[i] = -1.f;
    kind_out[i] = kPrimNone;
  }
}

template <typename T>
T* to_device(const std::vector<T>& v) {
  T* d = nullptr;
  if (v.empty()) return nullptr;
  cudaMalloc(&d, v.size() * sizeof(T));
  cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}

}  // namespace

TEST(core_cuda, rng_matches_host) {
  const int n = 4096;
  float* d = nullptr;
  cudaMalloc(&d, 2 * n * sizeof(float));
  rng_kernel<<<(n + 127) / 128, 128>>>(d, n);
  std::vector<float> h(2 * n);
  cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d);
  CHECK(cudaGetLastError() == cudaSuccess);
  int mismatches = 0;
  for (int i = 0; i < n; ++i) {
    Sampler s(static_cast<uint32_t>(i), 3u, 9u);
    if (h[2 * i] != s.next()) ++mismatches;
    if (h[2 * i + 1] != rand01(static_cast<uint32_t>(i), 7u, 2u)) ++mismatches;
  }
  CHECK_MSG(mismatches == 0, std::to_string(mismatches) + " mismatches");
}

TEST(core_cuda, closest_hit_matches_host) {
  const Scene scene = make_s4_unseen();
  SceneView host_view = scene.view();
  std::vector<Ray> rays;
  const int w = 64, hgt = 64;
  for (int y = 0; y < hgt; ++y)
    for (int x = 0; x < w; ++x) rays.push_back(scene.camera.generate(x + 0.5f, y + 0.5f, w, hgt));
  const int n = static_cast<int>(rays.size());

  SceneView dv = host_view;
  dv.spheres = to_device(scene.spheres);
  dv.planes = to_device(scene.planes);
  dv.triangles = to_device(scene.triangles);
  dv.lights = to_device(scene.lights);
  dv.materials = to_device(scene.materials);
  Ray* d_rays = to_device(rays);
  float* d_t = nullptr;
  uint32_t* d_kind = nullptr;
  cudaMalloc(&d_t, n * sizeof(float));
  cudaMalloc(&d_kind, n * sizeof(uint32_t));
  hit_kernel<<<(n + 127) / 128, 128>>>(dv, d_rays, d_t, d_kind, n);
  std::vector<float> t(n);
  std::vector<uint32_t> kind(n);
  cudaMemcpy(t.data(), d_t, n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(kind.data(), d_kind, n * sizeof(uint32_t), cudaMemcpyDeviceToHost);
  CHECK(cudaGetLastError() == cudaSuccess);
  cudaFree((void*)dv.spheres); cudaFree((void*)dv.planes); cudaFree((void*)dv.triangles);
  cudaFree((void*)dv.lights); cudaFree((void*)dv.materials); cudaFree(d_rays); cudaFree(d_t); cudaFree(d_kind);

  int kind_mismatch = 0;
  double max_rel = 0;
  for (int i = 0; i < n; ++i) {
    Hit h;
    const bool hit = closest_hit(host_view, rays[i], 1e-4f, kInfinity, h);
    if ((hit ? h.kind : kPrimNone) != kind[i]) ++kind_mismatch;
    if (hit) max_rel = std::max(max_rel, static_cast<double>(std::fabs(h.t - t[i]) / h.t));
  }
  CHECK_MSG(kind_mismatch == 0, std::to_string(kind_mismatch) + " kind mismatches");
  CHECK_MSG(max_rel < 1e-5, "max relative t error " + std::to_string(max_rel));
}
