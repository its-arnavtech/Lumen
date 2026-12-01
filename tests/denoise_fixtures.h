// Reader for tests/fixtures/denoiser (written by tools/make_denoiser_fixture.py).
#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "lumen/render/framebuffer.h"

namespace lumen_test {

inline std::string denoiser_fixture(const std::string& name) { return std::string(LUMEN_DENOISER_FIXTURES) + "/" + name; }

// .bin: int32 height, int32 width, then float32 planes.
inline std::vector<float> read_floats(const std::string& path, int& h, int& w) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const std::streamsize size = f.tellg();
  f.seekg(0);
  int32_t hw[2];
  f.read(reinterpret_cast<char*>(hw), 8);
  h = hw[0];
  w = hw[1];
  std::vector<float> v(static_cast<size_t>((size - 8) / 4));
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
  return v;
}

inline lumen::Framebuffer fixture_frame() {
  int h = 0, w = 0;
  const std::vector<float> v = read_floats(denoiser_fixture("frame.bin"), h, w);
  lumen::Framebuffer fb;
  fb.resize(w, h);
  const size_t n = static_cast<size_t>(w) * h;
  if (v.size() != 10 * n) throw std::runtime_error("frame.bin: unexpected size");
  std::copy(v.begin(), v.begin() + 3 * n, fb.beauty.begin());
  std::copy(v.begin() + 3 * n, v.begin() + 6 * n, fb.albedo.begin());
  std::copy(v.begin() + 6 * n, v.begin() + 9 * n, fb.normal.begin());
  std::copy(v.begin() + 9 * n, v.end(), fb.depth.begin());
  return fb;
}

inline std::vector<float> fixture_expected(const std::string& variant) {
  int h = 0, w = 0;
  return read_floats(denoiser_fixture(variant + "_expected.bin"), h, w);
}

}  // namespace lumen_test
