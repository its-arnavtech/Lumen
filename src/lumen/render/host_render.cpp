#include "lumen/render/host_render.h"

#include <chrono>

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

}  // namespace

RenderStats render_host(const SceneView& scene, const RenderSettings& s, Framebuffer& out) {
  out.resize(static_cast<int>(s.width), static_cast<int>(s.height));
  RenderStats stats;
  const auto t0 = std::chrono::steady_clock::now();
  const float inv_spp = 1.f / static_cast<float>(s.spp);
  for (uint32_t py = 0; py < s.height; ++py) {
    for (uint32_t px = 0; px < s.width; ++px) {
      Vec3 sum(0.f), albedo(0.f), normal(0.f);
      float depth = 0.f;
      for (uint32_t k = 0; k < s.spp; ++k) {
        Aov aov;
        const PathResult r = trace_path(scene, s, px, py, s.sample_offset + k, &aov);
        sum += r.radiance;
        albedo += aov.albedo;
        normal += aov.normal;
        depth += aov.depth;
        stats.rays += r.rays;
      }
      const size_t i = static_cast<size_t>(py) * s.width + px;
      out.beauty[3 * i + 0] = sum.x * inv_spp;
      out.beauty[3 * i + 1] = sum.y * inv_spp;
      out.beauty[3 * i + 2] = sum.z * inv_spp;
      store_aov(out, i, albedo * inv_spp, normal * inv_spp, depth * inv_spp);
    }
  }
  stats.milliseconds = elapsed_ms(t0);
  return stats;
}

RenderStats render_aov_host(const SceneView& scene, const RenderSettings& s, Framebuffer& out) {
  out.resize(static_cast<int>(s.width), static_cast<int>(s.height));
  RenderStats stats;
  const auto t0 = std::chrono::steady_clock::now();
  const float inv_spp = 1.f / static_cast<float>(s.spp);
  for (uint32_t py = 0; py < s.height; ++py) {
    for (uint32_t px = 0; px < s.width; ++px) {
      Vec3 albedo(0.f), normal(0.f);
      float depth = 0.f;
      for (uint32_t k = 0; k < s.spp; ++k) {
        const Aov aov = trace_aov(scene, s, px, py, s.sample_offset + k);
        albedo += aov.albedo;
        normal += aov.normal;
        depth += aov.depth;
      }
      stats.rays += s.spp;
      store_aov(out, static_cast<size_t>(py) * s.width + px, albedo * inv_spp, normal * inv_spp, depth * inv_spp);
    }
  }
  stats.milliseconds = elapsed_ms(t0);
  return stats;
}

}  // namespace lumen
