// Multithreaded CPU back end (#10): output must be bit-identical to the serial
// host reference for every thread count, tile size and image shape.
#include <atomic>
#include <cstring>
#include <string>
#include <vector>

#include "lumen/render/cpu_render.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;

namespace {

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool same_framebuffer(const Framebuffer& a, const Framebuffer& b) {
  return a.width == b.width && a.height == b.height && same_bits(a.beauty, b.beauty) &&
         same_bits(a.albedo, b.albedo) && same_bits(a.normal, b.normal) && same_bits(a.depth, b.depth);
}

RenderSettings make_settings(uint32_t w, uint32_t h, uint32_t spp, uint32_t seed) {
  RenderSettings s;
  s.width = w;
  s.height = h;
  s.spp = spp;
  s.seed = seed;
  return s;
}

}  // namespace

TEST(cpu, bit_identical_to_host_for_any_thread_count) {
  // S2 has glass, a mirror and a checker floor; 37x29 is not a multiple of any tile size.
  Scene scene = make_builtin_scene("s2_mirror_glass");
  scene.build_bvh();
  const RenderSettings s = make_settings(37, 29, 8, 11);
  Framebuffer ref;
  const RenderStats ref_stats = render_host(scene.view(), s, ref);
  for (int threads : {1, 2, 3, 8}) {
    for (int tile : {1, 7, 16, 64}) {
      CpuOptions o;
      o.threads = threads;
      o.tile = tile;
      Framebuffer fb;
      const RenderStats st = render_cpu(scene.view(), s, fb, o);
      CHECK_MSG(same_framebuffer(fb, ref), "threads " + std::to_string(threads) + ", tile " + std::to_string(tile));
      CHECK(st.rays == ref_stats.rays);
    }
  }
}

TEST(cpu, bit_identical_with_triangles_and_bvh) {
  Scene scene = make_builtin_scene("s1_cornell");
  scene.build_bvh();
  const RenderSettings s = make_settings(32, 32, 4, 3);
  Framebuffer ref, fb;
  render_host(scene.view(), s, ref);
  CpuOptions o;
  o.threads = 4;
  render_cpu(scene.view(), s, fb, o);
  CHECK(same_framebuffer(fb, ref));
}

TEST(cpu, aov_pass_matches_host) {
  Scene scene = make_builtin_scene("s2_mirror_glass");
  scene.build_bvh();
  const RenderSettings s = make_settings(33, 21, 4, 5);
  Framebuffer ref, fb;
  const RenderStats rs = render_aov_host(scene.view(), s, ref);
  CpuOptions o;
  o.threads = 3;
  const RenderStats cs = render_aov_cpu(scene.view(), s, fb, o);
  CHECK(same_framebuffer(fb, ref));
  CHECK(cs.rays == rs.rays);
}

TEST(cpu, sample_offset_and_seed_are_honoured) {
  Scene scene = make_builtin_scene("s1_cornell");
  scene.build_bvh();
  RenderSettings s = make_settings(16, 16, 2, 9);
  s.sample_offset = 5;
  Framebuffer ref, fb;
  render_host(scene.view(), s, ref);
  render_cpu(scene.view(), s, fb);
  CHECK(same_framebuffer(fb, ref));
  s.seed = 10;
  Framebuffer other;
  render_cpu(scene.view(), s, other);
  CHECK(!same_bits(other.beauty, ref.beauty));
}

TEST(cpu, renders_the_demo_scene) {
  Scene scene = make_builtin_scene("demo");
  scene.build_bvh();
  const RenderSettings s = make_settings(24, 24, 2, 1);
  Framebuffer ref, fb;
  render_host(scene.view(), s, ref);
  render_cpu(scene.view(), s, fb);
  CHECK(same_framebuffer(fb, ref));
  double sum = 0;
  for (float v : fb.beauty) sum += v;
  CHECK(sum > 0.0);
}

TEST(cpu, progress_reports_monotonically_and_ends_at_one) {
  Scene scene = make_builtin_scene("s0_furnace");
  scene.build_bvh();
  const RenderSettings s = make_settings(64, 64, 1, 0);
  std::vector<double> seen;
  CpuOptions o;
  o.threads = 4;
  o.tile = 8;
  o.progress = [&](double f) { seen.push_back(f); };  // calls are serialized
  Framebuffer fb;
  render_cpu(scene.view(), s, fb, o);
  CHECK(!seen.empty());
  for (size_t i = 1; i < seen.size(); ++i) CHECK(seen[i] >= seen[i - 1]);
  CHECK_NEAR(seen.back(), 1.0, 1e-12);
}

TEST(cpu, thread_defaults_are_sane) {
  CHECK(cpu_default_threads() >= 1);
  const std::string name = cpu_threading_backend();
  CHECK(name == "openmp" || name == "std::thread");
}
