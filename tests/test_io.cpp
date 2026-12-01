// Half conversion and EXR I/O (#13).
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "lumen/io/exr.h"
#include "lumen/io/half.h"
#include "lumen/render/host_render.h"
#include "lumen/render/metrics.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;

namespace {

std::string temp_path(const std::string& name) {
  const auto dir = std::filesystem::temp_directory_path() / "lumen_tests";
  std::filesystem::create_directories(dir);
  return (dir / name).string();
}

float quantize(float v) { return half_to_float(float_to_half(v)); }

}  // namespace

TEST(io, half_round_trips_every_value) {
  int bad = 0;
  for (uint32_t h = 0; h < 65536; ++h) {
    const float f = half_to_float(static_cast<uint16_t>(h));
    const uint16_t back = float_to_half(f);
    if (std::isnan(f)) {
      if (!std::isnan(half_to_float(back))) ++bad;
    } else if (back != h) {
      ++bad;
    }
  }
  CHECK_MSG(bad == 0, std::to_string(bad) + " values do not round-trip");
}

TEST(io, half_rounding) {
  CHECK(float_to_half(1.f) == 0x3c00);
  CHECK(float_to_half(-2.f) == 0xc000);
  CHECK(float_to_half(65504.f) == 0x7bff);
  CHECK(float_to_half(65520.f) == 0x7c00);          // rounds up to Inf
  CHECK(float_to_half(std::ldexp(1.f, -24)) == 0x0001);  // smallest subnormal
  CHECK(float_to_half(1e-9f) == 0x0000);
  CHECK(float_to_half(1.f + std::ldexp(1.f, -11)) == 0x3c00);      // tie -> even
  CHECK(float_to_half(1.f + 3 * std::ldexp(1.f, -11)) == 0x3c02);  // tie -> even (up)
  CHECK(float_to_half(std::numeric_limits<float>::infinity()) == 0x7c00);
  CHECK(std::isnan(half_to_float(float_to_half(std::numeric_limits<float>::quiet_NaN()))));
  CHECK_NEAR(half_to_float(0x3555), 0.333251953125, 0);
}

TEST(io, exr_round_trip_is_exact_after_quantization) {
  const int w = 37, h = 23;
  std::vector<float> rgb(3 * w * h), z(w * h);
  for (int i = 0; i < w * h; ++i) {
    rgb[3 * i] = 0.001f * i;
    rgb[3 * i + 1] = std::sin(0.1f * i) * 3.f;
    rgb[3 * i + 2] = 1e5f;  // above half range: clamped to 65504, never Inf
    z[i] = 0.5f + 0.25f * (i % 17);
  }
  const std::string p = temp_path("rgb.exr"), pz = temp_path("depth.exr");
  write_exr_rgb(p, w, h, rgb.data(), {{"lumenScene", "unit test"}, {"lumenSpp", "16"}});
  write_exr_channel(pz, w, h, z.data(), "Z");
  const ExrImage a = read_exr(p), b = read_exr(pz);
  CHECK(a.width == w && a.height == h);
  CHECK(a.has("R") && a.has("G") && a.has("B") && a.channels.size() == 3);
  CHECK(a.attributes.at("lumenScene") == "unit test");
  CHECK(a.attributes.at("lumenSpp") == "16");
  const std::vector<float> back = a.interleave({"R", "G", "B"});
  int bad = 0;
  for (int i = 0; i < 3 * w * h; ++i) {
    const float expect = quantize(std::fmin(rgb[i], kHalfMax));
    if (back[i] != expect) ++bad;
  }
  CHECK_MSG(bad == 0, std::to_string(bad) + " mismatches");
  CHECK(b.has("Z") && b.channels.size() == 1);
  CHECK(b.channels.at("Z")[5] == quantize(z[5]));
}

TEST(io, exr_rejects_bad_files) {
  const std::string p = temp_path("not_exr.exr");
  FILE* f = std::fopen(p.c_str(), "wb");
  std::fputs("definitely not an EXR file", f);
  std::fclose(f);
  bool threw = false;
  try {
    read_exr(p);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    read_exr(temp_path("missing_file.exr"));
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(io, frame_layout_matches_data_contract) {
  const Scene scene = make_s1_cornell();
  RenderSettings s;
  s.width = 32;
  s.height = 24;
  s.spp = 2;
  Framebuffer fb;
  render_host(scene.view(), s, fb);
  const std::string dir = temp_path("frame_0000");
  std::filesystem::remove_all(dir);
  write_frame_aovs(dir, fb);
  write_frame_beauty(dir, 0, fb);
  write_frame_beauty(dir, 7, fb);
  write_frame_reference(dir, fb);
  for (const char* name : {"beauty_s0.exr", "beauty_s7.exr", "albedo.exr", "normal.exr", "depth.exr", "ref.exr"})
    CHECK_MSG(std::filesystem::exists(std::filesystem::path(dir) / name), name);
  const ExrImage n = read_exr(frame_file_path(dir, "normal"));
  const ExrImage d = read_exr(frame_file_path(dir, "depth"));
  CHECK(n.width == 32 && n.height == 24 && n.has("R") && n.has("G") && n.has("B"));
  CHECK(d.has("Z") && d.channels.size() == 1);
  CHECK(d.channels.at("Z")[100] == quantize(fb.depth[100]));
}

TEST(io, compare_metrics) {
  const std::vector<float> ref = {1.f, 2.f, 3.f, 2.f};
  const std::vector<float> same = ref, off = {1.1f, 2.f, 2.9f, 2.f};
  const ImageDiff d0 = compare_images(same, ref);
  CHECK_NEAR(d0.mae, 0.0, 0);
  CHECK(std::isinf(d0.psnr));
  const ImageDiff d1 = compare_images(off, ref);
  CHECK_NEAR(d1.mean_ref, 2.0, 1e-9);
  CHECK_NEAR(d1.mae, 0.05, 1e-6);
  CHECK_NEAR(d1.mae_fraction, 0.025, 1e-6);
  CHECK_NEAR(d1.rmse, std::sqrt(0.005), 1e-6);
  CHECK_NEAR(d1.psnr, 10.0 * std::log10(1.0 / 0.005), 1e-3);
}
