#include "lumen/render/cpu_render.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace lumen {

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void store_aov(Framebuffer& out, size_t i, const Vec3& albedo, const Vec3& normal, float depth) {
  out.albedo[3 * i + 0] = albedo.x;
  out.albedo[3 * i + 1] = albedo.y;
  out.albedo[3 * i + 2] = albedo.z;
  out.normal[3 * i + 0] = normal.x;
  out.normal[3 * i + 1] = normal.y;
  out.normal[3 * i + 2] = normal.z;
  out.depth[i] = depth;
}

int resolve_threads(int requested) { return requested > 0 ? requested : cpu_default_threads(); }

// Runs fn(tile_index) for every tile on `threads` workers, dynamic schedule.
template <typename Fn>
void parallel_tiles(int tiles, int threads, Fn&& fn) {
  threads = std::max(1, std::min(threads, tiles));
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int t = 0; t < tiles; ++t) fn(t);
#else
  std::atomic<int> next{0};
  auto worker = [&]() {
    for (int t = next++; t < tiles; t = next++) fn(t);
  };
  std::vector<std::thread> pool;
  for (int i = 1; i < threads; ++i) pool.emplace_back(worker);
  worker();
  for (auto& th : pool) th.join();
#endif
}

// Shared driver: tiles the image and calls pixel(px, py, rays_out) per pixel.
template <typename PixelFn>
RenderStats run_tiles(const RenderSettings& s, const CpuOptions& options, PixelFn&& pixel) {
  const int tile = std::max(1, options.tile);
  const int tiles_x = (static_cast<int>(s.width) + tile - 1) / tile;
  const int tiles_y = (static_cast<int>(s.height) + tile - 1) / tile;
  const int tiles = tiles_x * tiles_y;
  std::vector<uint64_t> tile_rays(static_cast<size_t>(tiles), 0);
  std::atomic<int> done{0};
  std::mutex progress_mutex;
  double last_reported = 0.0;

  const auto t0 = std::chrono::steady_clock::now();
  parallel_tiles(tiles, resolve_threads(options.threads), [&](int t) {
    const int x0 = (t % tiles_x) * tile, y0 = (t / tiles_x) * tile;
    const int x1 = std::min(x0 + tile, static_cast<int>(s.width));
    const int y1 = std::min(y0 + tile, static_cast<int>(s.height));
    uint64_t rays = 0;
    for (int py = y0; py < y1; ++py)
      for (int px = x0; px < x1; ++px) rays += pixel(static_cast<uint32_t>(px), static_cast<uint32_t>(py));
    tile_rays[static_cast<size_t>(t)] = rays;
    const int finished = ++done;
    if (options.progress) {
      const double frac = static_cast<double>(finished) / static_cast<double>(tiles);
      std::lock_guard<std::mutex> lock(progress_mutex);
      if (frac - last_reported >= 0.01 || finished == tiles) {
        last_reported = frac;
        options.progress(frac);
      }
    }
  });

  RenderStats stats;
  stats.milliseconds = elapsed_ms(t0);
  for (uint64_t r : tile_rays) stats.rays += r;  // integer sum: independent of scheduling
  return stats;
}

}  // namespace

int cpu_default_threads() {
#if defined(_OPENMP)
  return std::max(1, omp_get_max_threads());
#else
  return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
#endif
}

const char* cpu_threading_backend() {
#if defined(_OPENMP)
  return "openmp";
#else
  return "std::thread";
#endif
}

// The per-pixel loops below are deliberately the same arithmetic, in the same
// order, as render_host() / render_aov_host(): that is what makes the output
// bit-identical to the serial reference.

RenderStats render_cpu(const SceneView& scene, const RenderSettings& s, Framebuffer& out, const CpuOptions& options) {
  out.resize(static_cast<int>(s.width), static_cast<int>(s.height));
  const float inv_spp = 1.f / static_cast<float>(s.spp);
  return run_tiles(s, options, [&](uint32_t px, uint32_t py) -> uint64_t {
    Vec3 sum(0.f), albedo(0.f), normal(0.f);
    float depth = 0.f;
    uint64_t rays = 0;
    for (uint32_t k = 0; k < s.spp; ++k) {
      Aov aov;
      const PathResult r = trace_path(scene, s, px, py, s.sample_offset + k, &aov);
      sum += r.radiance;
      albedo += aov.albedo;
      normal += aov.normal;
      depth += aov.depth;
      rays += r.rays;
    }
    const size_t i = static_cast<size_t>(py) * s.width + px;
    out.beauty[3 * i + 0] = sum.x * inv_spp;
    out.beauty[3 * i + 1] = sum.y * inv_spp;
    out.beauty[3 * i + 2] = sum.z * inv_spp;
    store_aov(out, i, albedo * inv_spp, normal * inv_spp, depth * inv_spp);
    return rays;
  });
}

RenderStats render_aov_cpu(const SceneView& scene, const RenderSettings& s, Framebuffer& out,
                           const CpuOptions& options) {
  out.resize(static_cast<int>(s.width), static_cast<int>(s.height));
  const float inv_spp = 1.f / static_cast<float>(s.spp);
  return run_tiles(s, options, [&](uint32_t px, uint32_t py) -> uint64_t {
    Vec3 albedo(0.f), normal(0.f);
    float depth = 0.f;
    for (uint32_t k = 0; k < s.spp; ++k) {
      const Aov aov = trace_aov(scene, s, px, py, s.sample_offset + k);
      albedo += aov.albedo;
      normal += aov.normal;
      depth += aov.depth;
    }
    store_aov(out, static_cast<size_t>(py) * s.width + px, albedo * inv_spp, normal * inv_spp, depth * inv_spp);
    return s.spp;
  });
}

}  // namespace lumen
