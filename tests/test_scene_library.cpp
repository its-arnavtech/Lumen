// Scene library (#18): every scenes/*.json loads, the PoC and demo files equal the
// built-in scenes bit for bit, and the dataset scenes are sane to render.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "lumen/render/cpu_render.h"
#include "lumen/scene/builtin.h"
#include "lumen/scene/loader.h"
#include "test_framework.h"

using namespace lumen;

namespace {

namespace fs = std::filesystem;

std::string scene_path(const std::string& name) { return (fs::path(LUMEN_SCENES_DIR) / (name + ".json")).string(); }

std::vector<std::string> library_names() {
  std::vector<std::string> names;
  for (const auto& e : fs::directory_iterator(LUMEN_SCENES_DIR))
    if (e.is_regular_file() && e.path().extension() == ".json") names.push_back(e.path().stem().string());
  std::sort(names.begin(), names.end());
  return names;
}

Framebuffer render(Scene& scene, uint32_t w, uint32_t h, uint32_t spp, uint32_t seed = 5) {
  scene.build_bvh();
  RenderSettings s;
  s.width = w;
  s.height = h;
  s.spp = spp;
  s.seed = seed;
  Framebuffer fb;
  render_cpu(scene.view(), s, fb);
  return fb;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

TEST(scene_library, dataset_scenes_present) {
  const auto names = library_names();
  for (const char* want : {"s0_furnace", "s1_cornell", "s2_mirror_glass", "s4_unseen", "demo", "cornell",
                           "mirror_glass", "studio", "mesh_cluster", "checker", "gallery", "held_out"})
    CHECK_MSG(std::find(names.begin(), names.end(), want) != names.end(), std::string("missing scenes/") + want + ".json");
}

TEST(scene_library, every_scene_loads_and_renders_finite_light) {
  for (const auto& name : library_names()) {
    Scene scene = load_scene(scene_path(name));
    Framebuffer fb = render(scene, 24, 24, 4);
    double sum = 0;
    bool finite = true;
    for (float v : fb.beauty) {
      finite = finite && std::isfinite(v) && v >= 0;
      sum += v;
    }
    CHECK_MSG(finite, name + ": non-finite or negative radiance");
    CHECK_MSG(sum > 0, name + ": black image");
  }
}

TEST(scene_library, poc_and_demo_files_match_builtins_bit_for_bit) {
  for (const char* name : {"s0_furnace", "s1_cornell", "s2_mirror_glass", "s4_unseen", "demo"}) {
    Scene a = make_builtin_scene(name);
    Scene b = load_scene(scene_path(name));
    const Framebuffer fa = render(a, 33, 25, 4), fb = render(b, 33, 25, 4);
    CHECK_MSG(same_bits(fa.beauty, fb.beauty), std::string(name) + ": beauty differs");
    CHECK_MSG(same_bits(fa.albedo, fb.albedo) && same_bits(fa.normal, fb.normal) && same_bits(fa.depth, fb.depth),
              std::string(name) + ": AOVs differ");
  }
}

TEST(scene_library, every_orbit_frame_of_a_dataset_scene_is_lit) {
  // A camera that leaves the room or passes behind the backdrop sees a dark (or flat) image; the
  // first/middle/last frames of every dataset scene must carry real light.
  for (const char* name : {"cornell", "mirror_glass", "studio", "mesh_cluster", "checker", "gallery", "held_out"}) {
    for (int frame : {0, 11, 23}) {
      Scene s = load_scene(scene_path(name));
      s.camera = s.orbit.camera_at(frame, 24);
      const Framebuffer fb = render(s, 24, 24, 8);
      double mean = 0;
      for (float v : fb.beauty) mean += v;
      mean /= static_cast<double>(fb.beauty.size());
      CHECK_MSG(mean > 0.03, std::string(name) + " frame " + std::to_string(frame) + ": mean radiance " + std::to_string(mean));
    }
  }
}

TEST(scene_library, mesh_cluster_uses_the_bvh_with_thousands_of_triangles) {
  Scene scene = load_scene(scene_path("mesh_cluster"));
  CHECK(scene.triangles.size() > 10000);
}

TEST(scene_library, furnace_scene_is_a_white_furnace) {
  Scene scene = load_scene(scene_path("s0_furnace"));
  const Framebuffer fb = render(scene, 32, 32, 64);
  double mean = 0;
  for (size_t i = 0; i < fb.beauty.size(); ++i) mean += fb.beauty[i];
  mean /= static_cast<double>(fb.beauty.size());
  CHECK_MSG(std::fabs(mean - 1.0) < 0.02, "furnace mean " + std::to_string(mean));
}
