// Native denoiser, CPU reference: weight loading and agreement with PyTorch (tests/fixtures/denoiser,
// written by tools/make_denoiser_fixture.py from python/src/lumen/infer.py).
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

#include "denoise_fixtures.h"
#include "lumen/denoise/denoise_cpu.h"
#include "lumen/denoise/weights.h"
#include "test_framework.h"

using namespace lumen;
using namespace lumen_test;

namespace {

// Max |a - b| / (|b| + floor) over all values.
double max_rel_error(const std::vector<float>& a, const std::vector<float>& b, double floor) {
  double worst = 0.0;
  for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]) / (std::fabs(b[i]) + floor));
  return worst;
}

bool throws_containing(const std::string& path, const std::string& needle) {
  try {
    denoise::load_weights(path);
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

}  // namespace

TEST(denoise, loads_the_exported_weights) {
  const denoise::Network net = denoise::load_weights(denoiser_fixture("log1p_depthnorm.lwt"));
  CHECK(net.base_width == 8);
  CHECK(net.depth == 3);
  CHECK(net.input_channels == 7);
  CHECK(net.log1p_input);
  CHECK(net.depth_normalize);
  CHECK(net.demodulate);
  CHECK(net.convs.size() == 2 + 2 * 2 + 2 * 2 + 1);
  CHECK(net.parameter_count() == 30067);  // printed by make_denoiser_fixture.py
  CHECK(net.stride() == 4);
  const denoise::Network plain = denoise::load_weights(denoiser_fixture("plain_nodepth.lwt"));
  CHECK(!plain.use_depth && !plain.demodulate && !plain.log1p_input && plain.input_channels == 6);
}

TEST(denoise, cpu_reference_matches_pytorch) {
  const Framebuffer frame = fixture_frame();
  for (const char* variant : {"log1p_depthnorm", "plain_nodepth"}) {
    const denoise::Network net = denoise::load_weights(denoiser_fixture(std::string(variant) + ".lwt"));
    std::vector<float> out;
    denoise::denoise_cpu(net, frame, out);
    const std::vector<float> expected = fixture_expected(variant);
    CHECK(out.size() == expected.size());
    size_t nonzero = 0;
    for (float v : expected) nonzero += v > 0.f;
    CHECK_MSG(nonzero > expected.size() / 10, std::string(variant) + ": fixture output mostly clamped to zero");
    const double err = max_rel_error(out, expected, 1e-3);
    CHECK_MSG(err < 1e-4, std::string(variant) + ": max relative error " + std::to_string(err));
  }
}

TEST(denoise, thread_count_does_not_change_the_result) {
  const Framebuffer frame = fixture_frame();
  const denoise::Network net = denoise::load_weights(denoiser_fixture("log1p_depthnorm.lwt"));
  std::vector<float> a, b;
  denoise::denoise_cpu(net, frame, a, 1);
  denoise::denoise_cpu(net, frame, b, 5);
  CHECK(a == b);  // each output channel is summed by one thread in a fixed order
}

TEST(denoise, bad_weight_files_are_clean_errors) {
  CHECK(throws_containing(denoiser_fixture("missing.lwt"), "cannot open"));
  const std::string bad = denoiser_fixture("frame.bin");  // right folder, wrong format
  CHECK(throws_containing(bad, "not a Lumen weight file"));
  // Truncated copy of a real file.
  std::ifstream src(denoiser_fixture("plain_nodepth.lwt"), std::ios::binary);
  std::string bytes((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
  const std::string tmp = "lumen_truncated_weights.lwt";
  std::ofstream(tmp, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 100));
  CHECK(throws_containing(tmp, "truncated"));
  std::remove(tmp.c_str());
}
