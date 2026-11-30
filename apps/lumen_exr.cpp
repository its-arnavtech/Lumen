// lumen_exr: inspect EXR files and produce/check the cross-language test pattern.
//
//   lumen_exr info FILE...           size, channels, per-channel min/max/mean, NaN/Inf, attributes
//   lumen_exr pattern OUT W H        writes channels B, G, R, Z with a known pattern
//   lumen_exr check-pattern IN       exits 0 if IN holds exactly that pattern
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#include "lumen/io/exr.h"

using namespace lumen;

namespace {

// Multiples of 0.25 in [-10, 15]: exactly representable in half precision.
float pattern_value(int x, int y, int c) { return static_cast<float>((x * 7 + y * 13 + c * 31) % 101) / 4.f - 10.f; }
const char* kPatternChannels[] = {"R", "G", "B", "Z"};

int info(const std::string& path) {
  const ExrImage img = read_exr(path);
  std::printf("%s: %dx%d, %zu channel(s)\n", path.c_str(), img.width, img.height, img.channels.size());
  for (const auto& kv : img.channels) {
    double lo = std::numeric_limits<double>::infinity(), hi = -lo, sum = 0;
    size_t nan = 0, inf = 0;
    for (float v : kv.second) {
      if (std::isnan(v)) { ++nan; continue; }
      if (std::isinf(v)) { ++inf; continue; }
      lo = std::fmin(lo, v);
      hi = std::fmax(hi, v);
      sum += v;
    }
    std::printf("  %-6s min %-12.6g max %-12.6g mean %-12.6g nan %zu inf %zu\n", kv.first.c_str(), lo, hi,
                sum / static_cast<double>(kv.second.size()), nan, inf);
  }
  for (const auto& kv : img.attributes) std::printf("  @%s = %s\n", kv.first.c_str(), kv.second.c_str());
  return 0;
}

int pattern(const std::string& path, int w, int h) {
  std::vector<std::vector<float>> data(4, std::vector<float>(static_cast<size_t>(w) * h));
  for (int c = 0; c < 4; ++c)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) data[c][static_cast<size_t>(y) * w + x] = pattern_value(x, y, c);
  std::vector<ExrChannelView> views;
  for (int c = 0; c < 4; ++c) views.push_back({kPatternChannels[c], data[c].data(), 1});
  write_exr(path, w, h, views, {{"lumenTest", "pattern"}});
  return 0;
}

int check_pattern(const std::string& path) {
  const ExrImage img = read_exr(path);
  size_t bad = 0;
  for (int c = 0; c < 4; ++c) {
    if (!img.has(kPatternChannels[c])) {
      std::printf("missing channel %s\n", kPatternChannels[c]);
      return 1;
    }
    const auto& v = img.channels.at(kPatternChannels[c]);
    for (int y = 0; y < img.height; ++y)
      for (int x = 0; x < img.width; ++x)
        if (v[static_cast<size_t>(y) * img.width + x] != pattern_value(x, y, c)) ++bad;
  }
  std::printf("%s: %zu mismatching values\n", path.c_str(), bad);
  return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "info" && argc > 2) {
      for (int i = 2; i < argc; ++i) info(argv[i]);
      return 0;
    }
    if (cmd == "pattern" && argc == 5) return pattern(argv[2], std::stoi(argv[3]), std::stoi(argv[4]));
    if (cmd == "check-pattern" && argc == 3) return check_pattern(argv[2]);
    std::printf("usage: lumen_exr info FILE... | pattern OUT W H | check-pattern IN\n");
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
