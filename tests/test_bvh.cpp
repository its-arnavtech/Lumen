// BVH build and traversal (#12).
#include <cmath>
#include <string>
#include <vector>

#include "lumen/bvh/bvh.h"
#include "lumen/core/intersect.h"
#include "lumen/core/rng.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;

namespace {

// Rays from outside the S3 box aimed at random points inside it, plus rays
// starting inside the box in random directions.
std::vector<Ray> random_rays(int n, uint32_t seed) {
  std::vector<Ray> rays;
  rays.reserve(n);
  for (int i = 0; i < n; ++i) {
    auto u = [&](uint32_t d) { return rand01(seed, static_cast<uint32_t>(i), d); };
    Vec3 target(2 * u(0) - 1, 2 * u(1) - 1, 2 * u(2) - 1);
    Vec3 origin;
    if (i % 2 == 0) {
      const float z = 1 - 2 * u(3), r = std::sqrt(std::fmax(0.f, 1 - z * z)), phi = kTwoPi * u(4);
      origin = Vec3(r * std::cos(phi), r * std::sin(phi), z) * 3.f;
    } else {
      origin = Vec3(2 * u(5) - 1, 2 * u(6) - 1, 2 * u(7) - 1);
      target = origin + Vec3(u(3) - 0.5f, u(4) - 0.5f, u(8) - 0.5f);
    }
    rays.emplace_back(origin, normalize(target - origin));
  }
  return rays;
}

struct TriHit {
  bool hit;
  uint32_t id;
  float t;
};

TriHit query(const SceneView& v, const Ray& r) {
  float tmax = kInfinity;
  uint32_t best = kInvalidIndex;
  const bool hit = closest_triangle(v, r, 0.f, tmax, best);
  return {hit, hit ? triangle_id(v, best) : kInvalidIndex, hit ? tmax : 0.f};
}

}  // namespace

TEST(bvh, hits_identical_to_brute_force) {
  for (uint32_t count : {1000u, 10000u}) {
    Scene scene = make_s3_triangles(count, 1);
    scene.build_bvh();
    const SceneView with = scene.view(true), without = scene.view(false);
    CHECK(with.num_bvh_nodes > 0 && without.num_bvh_nodes == 0);
    const std::vector<Ray> rays = random_rays(count == 1000u ? 50000 : 20000, 11);
    int mismatches = 0, hits = 0;
    for (const Ray& r : rays) {
      const TriHit a = query(with, r), b = query(without, r);
      if (a.hit != b.hit || a.id != b.id || a.t != b.t) ++mismatches;
      hits += a.hit;
      CHECK(any_triangle(with, r, 0.f, kInfinity) == b.hit);
    }
    CHECK_MSG(mismatches == 0, std::to_string(count) + " triangles: " + std::to_string(mismatches) + " mismatches");
    // The comparison must actually exercise hits, not just misses.
    CHECK_MSG(hits > static_cast<int>(rays.size()) / 20, std::to_string(hits) + " hits of " + std::to_string(rays.size()));
  }
}

TEST(bvh, exact_ties_resolve_to_lowest_id) {
  // Two coincident triangles: both orders must report authoring id 0.
  SceneBuilder b("tie");
  const uint32_t m = b.add_material(make_diffuse(Vec3(0.5f)));
  for (int k = 0; k < 40; ++k) {  // enough triangles to get a real tree
    const float x = static_cast<float>(k % 8) * 0.3f, y = static_cast<float>(k / 8) * 0.3f;
    b.add_triangle(Vec3(x, y, -1), Vec3(x + 0.2f, y, -1), Vec3(x, y + 0.2f, -1), m);
  }
  b.add_triangle(Vec3(0, 0, -1), Vec3(0.2f, 0, -1), Vec3(0, 0.2f, -1), m);  // duplicate of triangle 0
  Scene scene = b.build();
  scene.build_bvh();
  const Ray r(Vec3(0.05f, 0.05f, 0), Vec3(0, 0, -1));
  CHECK(query(scene.view(true), r).id == 0);
  CHECK(query(scene.view(false), r).id == 0);
}

TEST(bvh, structure_is_valid) {
  for (uint32_t count : {1u, 2u, 7u, 1000u, 50000u}) {
    Scene scene = make_s3_triangles(count, 3);
    scene.build_bvh();
    Bvh bvh;
    bvh.nodes = scene.bvh_nodes;
    const std::string err = validate_bvh(bvh, scene.triangles);
    CHECK_MSG(err.empty(), std::to_string(count) + ": " + err);
    CHECK(scene.bvh_stats.max_depth < 64);
    CHECK(scene.bvh_stats.max_leaf_size <= 4);
    // triangle_ids is a permutation.
    std::vector<int> seen(count, 0);
    for (uint32_t id : scene.triangle_ids) seen[id]++;
    bool perm = true;
    for (int s : seen) perm = perm && s == 1;
    CHECK(perm);
  }
}

TEST(bvh, degenerate_input_terminates) {
  // 500 identical triangles: no SAH split exists; the builder must still terminate.
  SceneBuilder b("degenerate");
  const uint32_t m = b.add_material(make_diffuse(Vec3(0.5f)));
  for (int i = 0; i < 500; ++i) b.add_triangle(Vec3(0, 0, -1), Vec3(1, 0, -1), Vec3(0, 1, -1), m);
  Scene scene = b.build();
  scene.build_bvh();
  Bvh bvh;
  bvh.nodes = scene.bvh_nodes;
  CHECK(validate_bvh(bvh, scene.triangles).empty());
  const TriHit h = query(scene.view(true), Ray(Vec3(0.2f, 0.2f, 0), Vec3(0, 0, -1)));
  CHECK(h.hit && h.id == 0);

  // A scene without triangles has no BVH and still renders.
  Scene s0 = make_s0_furnace();
  s0.build_bvh();
  CHECK(!s0.has_bvh());
  CHECK(s0.view().num_bvh_nodes == 0);
}

TEST(bvh, renders_identical_with_and_without_bvh) {
  for (const char* name : {"s3_triangles", "s1_cornell", "s4_unseen"}) {
    Scene scene = make_builtin_scene(name);
    scene.build_bvh();
    RenderSettings s;
    s.width = 40;
    s.height = 32;
    s.spp = 4;
    Framebuffer a, b;
    render_host(scene.view(true), s, a);
    render_host(scene.view(false), s, b);
    CHECK_MSG(a.beauty == b.beauty, name);
    CHECK_MSG(a.normal == b.normal, name);
  }
}

TEST(bvh, sah_beats_brute_force_cost) {
  Scene scene = make_s3_triangles(100000, 1);
  scene.build_bvh();
  // Expected cost per ray, in units of one triangle test, must be far below
  // the 100k tests brute force needs.
  CHECK_MSG(scene.bvh_stats.sah_cost < 200.0, "SAH cost " + std::to_string(scene.bvh_stats.sah_cost));
  CHECK(scene.bvh_stats.nodes < 2 * 100000);
}
