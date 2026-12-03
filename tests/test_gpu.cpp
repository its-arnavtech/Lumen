// GPU back end (#4): agreement with the host reference renderer.
#include <cmath>
#include <string>

#include "lumen/gpu/gpu_render.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/builtin.h"
#include "lumen/scene/mesh.h"
#include "lumen/scene/obj.h"
#include "obj_fixtures.h"
#include "test_framework.h"

using namespace lumen;

namespace {

RenderSettings settings(uint32_t w, uint32_t h, uint32_t spp) {
  RenderSettings s;
  s.width = w;
  s.height = h;
  s.spp = spp;
  return s;
}

double mean_of(const std::vector<float>& v) {
  double s = 0;
  for (float x : v) s += x;
  return s / static_cast<double>(v.size());
}

// Mean absolute error as a fraction of the mean pixel value (PoC E2 metric).
double mae_fraction(const std::vector<float>& a, const std::vector<float>& ref) {
  double err = 0;
  for (size_t i = 0; i < a.size(); ++i) err += std::fabs(double(a[i]) - ref[i]);
  return err / static_cast<double>(a.size()) / mean_of(ref);
}

}  // namespace

TEST(gpu, device_present) {
  CHECK(gpu::available());
  const gpu::DeviceInfo d = gpu::device_info();
  CHECK(!d.name.empty());
  CHECK(d.sm_major >= 5);
}

TEST(gpu, white_furnace_s0) {
  const Scene scene = make_s0_furnace();
  gpu::GpuRenderer r(scene);
  Framebuffer fb;
  r.render(settings(128, 128, 64), fb);
  const double m = mean_of(fb.beauty);
  CHECK_MSG(std::fabs(m - 1.0) < 1e-3, "GPU furnace mean " + std::to_string(m));
}

TEST(gpu, matches_host_reference) {
  for (const char* name : {"s1_cornell", "s2_mirror_glass", "s4_unseen"}) {
    const Scene scene = make_builtin_scene(name);
    const RenderSettings s = settings(64, 64, 64);
    Framebuffer host, dev;
    const RenderStats hs = render_host(scene.view(), s, host);
    gpu::GpuRenderer r(scene);
    const RenderStats gs = r.render(s, dev);
    const double mae = mae_fraction(dev.beauty, host.beauty);
    CHECK_MSG(mae < 0.01, std::string(name) + " MAE " + std::to_string(100 * mae) + "% of mean");
    CHECK_MSG(mae_fraction(dev.normal, host.normal) < 1e-3, name);
    CHECK_MSG(std::fabs(double(gs.rays) - double(hs.rays)) / double(hs.rays) < 0.01,
              std::string(name) + " ray counts " + std::to_string(gs.rays) + " vs " + std::to_string(hs.rays));
  }
}

TEST(gpu, launch_splitting_does_not_change_the_image) {
  const Scene scene = make_s2_mirror_glass();
  const RenderSettings s = settings(48, 40, 24);
  Framebuffer one, many;
  gpu::GpuOptions o;
  o.max_paths_per_launch = 1ull << 40;  // everything in one launch
  gpu::GpuRenderer r(scene, o);
  r.render(s, one);
  o.max_paths_per_launch = 48 * 40 * 5;  // 5 samples per launch, last launch partial
  r.set_options(o);
  r.render(s, many);
  CHECK(one.beauty == many.beauty);
  CHECK(one.albedo == many.albedo);
  CHECK(one.depth == many.depth);
}

TEST(gpu, deterministic_and_seeded) {
  const Scene scene = make_s1_cornell();
  gpu::GpuRenderer r(scene);
  RenderSettings s = settings(32, 32, 8);
  Framebuffer a, b, c;
  r.render(s, a);
  r.render(s, b);
  s.seed = 3;
  r.render(s, c);
  CHECK(a.beauty == b.beauty);
  CHECK(a.beauty != c.beauty);
}

TEST(gpu, beauty_only_render_skips_the_aovs) {
  // GpuOptions::download_aovs = false (the live viewer): same beauty, no AOV buffers, and
  // render_aov still fills them.
  const Scene scene = make_s1_cornell();
  gpu::GpuRenderer full(scene);
  gpu::GpuOptions options;
  options.download_aovs = false;
  gpu::GpuRenderer lean(scene, options);
  const RenderSettings s = settings(24, 16, 4);
  Framebuffer a, b, g;
  full.render(s, a);
  b.albedo.assign(5, 1.f);  // a stale buffer from an earlier frame must not survive
  lean.render(s, b);
  CHECK(b.width == 24 && b.height == 16);
  CHECK(a.beauty == b.beauty);
  CHECK(b.albedo.empty() && b.normal.empty() && b.depth.empty());
  lean.render_aov(s, g);
  CHECK(g.albedo == a.albedo);
  CHECK(g.normal == a.normal);
  CHECK(g.depth == a.depth);
}

TEST(gpu, aov_pass_matches_beauty_pass) {
  const Scene scene = make_s4_unseen();
  gpu::GpuRenderer r(scene);
  Framebuffer beauty, aov;
  r.render(settings(40, 30, 3), beauty);
  r.render_aov(settings(40, 30, 3), aov);
  CHECK(beauty.normal == aov.normal);
  CHECK(beauty.depth == aov.depth);
  CHECK(beauty.albedo == aov.albedo);
  // The guides are not all zero: an AOV kernel that dropped one would still pass the equalities above
  // if the beauty kernel dropped it too.
  double a = 0, n = 0, d = 0;
  for (float v : aov.albedo) a += v;
  for (float v : aov.normal) n += std::fabs(v);
  for (float v : aov.depth) d += v;
  CHECK(a > 0 && n > 0 && d > 0);
}

TEST(gpu, odd_resolutions_and_memory_report) {
  const Scene scene = make_s1_cornell();
  gpu::GpuRenderer r(scene);
  Framebuffer fb;
  const RenderSettings s = settings(37, 19, 8);  // not a multiple of the 16x8 block
  r.render(s, fb);
  CHECK(fb.width == 37 && fb.height == 19);
  bool any_lit = false;
  for (float v : fb.beauty) any_lit = any_lit || v > 0.f;
  CHECK(any_lit);
  // The edge blocks must not write outside the image: threads past the right
  // or bottom edge would otherwise wrap into other pixels and brighten them.
  Framebuffer host;
  render_host(scene.view(), s, host);
  const double mae = mae_fraction(fb.beauty, host.beauty);
  CHECK_MSG(mae < 0.01, "odd-size beauty MAE " + std::to_string(100 * mae) + "% of mean");
  CHECK_MSG(mae_fraction(fb.normal, host.normal) < 1e-3, "odd-size normals");
  CHECK_MSG(mae_fraction(fb.albedo, host.albedo) < 1e-3, "odd-size albedo");
  CHECK(r.scene_bytes() > 0);
  CHECK(r.buffer_bytes() >= 37u * 19u * 10u * sizeof(float));
  CHECK(r.peak_device_bytes_used() > 0);
}

TEST(gpu, bvh_matches_brute_force_and_host) {
  Scene scene = make_s3_triangles(20000, 1);
  scene.build_bvh();
  RenderSettings s = settings(64, 64, 16);
  Framebuffer host_bvh, dev_bvh, dev_brute;
  render_host(scene.view(true), s, host_bvh);
  gpu::GpuOptions o;
  gpu::GpuRenderer r(scene, o);
  r.render(s, dev_bvh);
  o.use_bvh = false;
  r.set_options(o);
  r.render(s, dev_brute);
  // Same hits on the device whether or not the BVH is used.
  CHECK(dev_bvh.normal == dev_brute.normal);
  CHECK(dev_bvh.depth == dev_brute.depth);
  const double mae = mae_fraction(dev_bvh.beauty, host_bvh.beauty);
  CHECK_MSG(mae < 0.01, "GPU vs host (BVH) MAE " + std::to_string(100 * mae) + "%");
}

TEST(gpu, debug_path_matches_host) {
  Scene scene = make_s1_cornell();
  scene.build_bvh();
  gpu::GpuRenderer r(scene);
  const RenderSettings s = settings(64, 64, 4);
  int compared = 0, identical_routes = 0;
  for (uint32_t k = 0; k < 32; ++k) {
    const uint32_t px = (k * 13) % 64, py = (k * 29) % 64;
    PathDebug hd, gd;
    Aov aov;
    const PathResult hr = trace_path(scene.view(), s, px, py, k % 4, &aov, &hd);
    const PathResult gr = r.debug_path(s, px, py, k % 4, gd);
    ++compared;
    bool same = hd.count == gd.count && hr.rays == gr.rays;
    for (uint32_t i = 0; same && i < hd.count; ++i)
      same = hd.v[i].kind == gd.v[i].kind && hd.v[i].index == gd.v[i].index && length(hd.v[i].p - gd.v[i].p) < 1e-4f;
    identical_routes += same;
  }
  // Diffuse-only scene: every sampled path should follow the same route on both.
  CHECK_MSG(identical_routes == compared, std::to_string(identical_routes) + " of " + std::to_string(compared));
}

TEST(gpu, tuned_and_simple_kernels_agree) {
  Scene scene = make_s3_triangles(20000, 2);
  scene.build_bvh();
  const RenderSettings s = settings(64, 48, 8);
  gpu::GpuOptions o;
  gpu::GpuRenderer r(scene, o);
  Framebuffer tuned, simple;
  r.render(s, tuned);
  o.kernel = gpu::Kernel::kSimple;
  r.set_options(o);
  r.render(s, simple);
  // Same arithmetic, different loads and register allocation: identical images.
  CHECK(tuned.beauty == simple.beauty);
  CHECK(tuned.normal == simple.normal);
  // The tuned kernel rejects blocks above its 128-thread launch bound.
  o.kernel = gpu::Kernel::kTuned;
  o.block_x = 16;
  o.block_y = 16;
  r.set_options(o);
  bool threw = false;
  try {
    r.render(s, tuned);
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(r.kernel_info().registers <= 64);
}

TEST(gpu, glossy_and_depth_of_field_match_host) {
  SceneBuilder b("glossy_dof");
  b.add_plane(Vec3(0, 1, 0), Vec3(0.f), b.add_material(make_checker(Vec3(0.8f), Vec3(0.2f), 2.f)));
  b.add_sphere(Vec3(-0.6f, 0.5f, 0.f), 0.5f, b.add_material(make_glossy(Vec3(0.95f, 0.7f, 0.3f), 0.3f)));
  b.add_sphere(Vec3(0.7f, 0.5f, -1.5f), 0.5f, b.add_material(make_glossy(Vec3(0.9f), 0.05f)));
  b.add_quad_light(Vec3(-1, 3, -1), Vec3(2, 0, 0), Vec3(0, 0, 2), Vec3(6.f));
  b.set_environment(Vec3(0.2f));
  Camera cam = Camera::look_at(Vec3(0, 1.2f, 3.5f), Vec3(-0.6f, 0.5f, 0.f), Vec3(0, 1, 0), 40.f);
  cam.lens_radius = 0.1f;
  b.set_camera(cam);
  Scene scene = b.build();
  scene.build_bvh();
  const RenderSettings s = settings(64, 48, 32);
  Framebuffer host, dev;
  render_host(scene.view(), s, host);
  gpu::GpuRenderer r(scene);
  r.render(s, dev);
  const double mae = mae_fraction(dev.beauty, host.beauty);
  CHECK_MSG(mae < 0.01, "glossy + DoF GPU vs host MAE " + std::to_string(100 * mae) + "%");
}

TEST(gpu, demo_scene_matches_host) {
  Scene scene = make_builtin_scene("demo");
  scene.build_bvh();
  const RenderSettings s = settings(80, 60, 32);
  Framebuffer host, dev;
  render_host(scene.view(), s, host);
  gpu::GpuRenderer r(scene);
  r.render(s, dev);
  const double mae = mae_fraction(dev.beauty, host.beauty);
  CHECK_MSG(mae < 0.01, "demo GPU vs host MAE " + std::to_string(100 * mae) + "%");
  bool finite = true;
  for (float v : dev.beauty) finite = finite && std::isfinite(v) && v >= 0.f;
  CHECK(finite);
}

// OBJ mesh through the BVH (#32): the GPU renders the imported triangles like the host does.
TEST(gpu, obj_mesh_through_the_bvh_matches_host) {
  SceneBuilder b("obj_ball");
  const uint32_t ball = b.add_material(make_diffuse(Vec3(0.7f, 0.3f, 0.2f)));
  const uint32_t floor_mat = b.add_material(make_diffuse(Vec3(0.6f)));
  add_mesh(b, parse_obj(lumen_test::sphere_obj(14, 20, 1.f), "ball.obj"), ball);
  b.add_plane(Vec3(0, 1, 0), Vec3(0, -1, 0), floor_mat);
  b.add_quad_light(Vec3(-1, 4, -1), Vec3(2, 0, 0), Vec3(0, 0, 2), Vec3(12.f));
  b.set_environment(Vec3(0.2f, 0.2f, 0.25f));
  b.set_camera(Camera::look_at(Vec3(0, 1, 4), Vec3(0, 0, 0), Vec3(0, 1, 0), 40.f));
  Scene scene = b.build();
  scene.build_bvh();
  CHECK(scene.has_bvh());
  const RenderSettings s = settings(64, 64, 64);
  Framebuffer host, dev;
  render_host(scene.view(), s, host);
  gpu::GpuRenderer r(scene);
  r.render(s, dev);
  const double mae = mae_fraction(dev.beauty, host.beauty);
  CHECK_MSG(mae < 0.01, "OBJ mesh MAE " + std::to_string(100 * mae) + "% of mean");
}
