// Linear float image buffers produced by every back end.
#pragma once

#include <cstdint>
#include <vector>

namespace lumen {

struct Framebuffer {
  int width = 0;
  int height = 0;
  std::vector<float> beauty;  // RGB, row-major, top row first
  std::vector<float> albedo;  // RGB
  std::vector<float> normal;  // XYZ, camera space, in [-1, 1]
  std::vector<float> depth;   // 1 channel, scene units

  void resize(int w, int h) {
    width = w;
    height = h;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    beauty.assign(3 * n, 0.f);
    albedo.assign(3 * n, 0.f);
    normal.assign(3 * n, 0.f);
    depth.assign(n, 0.f);
  }
  size_t pixel_count() const { return static_cast<size_t>(width) * static_cast<size_t>(height); }
};

struct RenderStats {
  double milliseconds = 0.0;  // render time, excluding file I/O
  uint64_t rays = 0;          // camera + bounce + shadow rays
  double mrays_per_second() const { return milliseconds > 0.0 ? static_cast<double>(rays) / (milliseconds * 1e3) : 0.0; }
};

}  // namespace lumen
