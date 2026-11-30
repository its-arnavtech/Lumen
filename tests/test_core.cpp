// Shared core I: math, RNG, camera, intersection, scene building (#2).
#include <cmath>
#include <vector>

#include "lumen/core/intersect.h"
#include "lumen/core/rng.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;

TEST(core, vec3_algebra) {
  const Vec3 a(1, 2, 3), b(-2, 0.5f, 4);
  CHECK_NEAR(dot(a, b), -2 + 1 + 12, 1e-6);
  const Vec3 c = cross(a, b);
  CHECK_NEAR(dot(c, a), 0, 1e-5);
  CHECK_NEAR(dot(c, b), 0, 1e-5);
  CHECK_NEAR(length(normalize(b)), 1, 1e-6);
  CHECK_NEAR(max_component(a), 3, 0);
  const Vec3 r = reflect(normalize(Vec3(1, -1, 0)), Vec3(0, 1, 0));
  CHECK_NEAR(r.x, std::sqrt(0.5), 1e-6);
  CHECK_NEAR(r.y, std::sqrt(0.5), 1e-6);
}

TEST(core, onb_is_orthonormal) {
  const Vec3 normals[] = {Vec3(0, 0, 1), Vec3(0, 0, -1), normalize(Vec3(1, 2, 3)), normalize(Vec3(-0.3f, 0.1f, -0.9f))};
  for (const Vec3& n : normals) {
    const Onb f(n);
    CHECK_NEAR(length(f.t), 1, 1e-5);
    CHECK_NEAR(length(f.b), 1, 1e-5);
    CHECK_NEAR(dot(f.t, f.b), 0, 1e-5);
    CHECK_NEAR(dot(f.t, f.n), 0, 1e-5);
    CHECK_NEAR(dot(f.b, f.n), 0, 1e-5);
    const Vec3 v = normalize(Vec3(0.3f, -0.4f, 0.8f));
    const Vec3 back = f.to_world(f.to_local(v));
    CHECK_NEAR(length(back - v), 0, 1e-5);
  }
}

TEST(core, rng_is_deterministic) {
  CHECK(pcg_hash(12345u) == pcg_hash(12345u));
  CHECK(rand01(7, 3, 1) == rand01(7, 3, 1));
  Sampler a(100, 5, 42), b(100, 5, 42), c(100, 5, 43), d(101, 5, 42);
  bool differs_seed = false, differs_pixel = false;
  for (int i = 0; i < 16; ++i) {
    const float x = a.next();
    CHECK(x == b.next());
    if (x != c.next()) differs_seed = true;
    if (x != d.next()) differs_pixel = true;
  }
  CHECK(differs_seed);
  CHECK(differs_pixel);
}

TEST(core, rng_is_uniform_and_decorrelated) {
  constexpr int kBins = 64;
  constexpr int kPixels = 4096, kDims = 64;
  std::vector<int> bins(kBins, 0);
  double sum = 0, sum_xy = 0, sum_x = 0, sum_y = 0, sum_xx = 0, sum_yy = 0;
  int n = 0, pairs = 0;
  for (uint32_t p = 0; p < kPixels; ++p) {
    Sampler s(p, 0, 1);
    float prev = s.next();
    for (int d = 0; d < kDims; ++d) {
      const float x = s.next();
      CHECK(x >= 0.f && x < 1.f);
      bins[static_cast<int>(x * kBins)]++;
      sum += x;
      ++n;
      sum_x += prev; sum_y += x; sum_xy += prev * x; sum_xx += prev * prev; sum_yy += x * x;
      ++pairs;
      prev = x;
    }
  }
  CHECK_NEAR(sum / n, 0.5, 0.005);
  // Chi-square with 63 degrees of freedom: 99.9th percentile is about 103.
  const double expected = static_cast<double>(n) / kBins;
  double chi2 = 0;
  for (int c : bins) chi2 += (c - expected) * (c - expected) / expected;
  CHECK_MSG(chi2 < 103.0, "chi2 = " + std::to_string(chi2));
  // Correlation between consecutive dimensions should be ~0.
  const double cov = sum_xy / pairs - (sum_x / pairs) * (sum_y / pairs);
  const double var_x = sum_xx / pairs - (sum_x / pairs) * (sum_x / pairs);
  const double var_y = sum_yy / pairs - (sum_y / pairs) * (sum_y / pairs);
  CHECK_NEAR(cov / std::sqrt(var_x * var_y), 0.0, 0.01);
}

TEST(core, ray_sphere) {
  const Sphere s{Vec3(0, 0, -5), 1.f, 0};
  float t = 0;
  // Head-on from outside: near surface at distance 4.
  CHECK(intersect_sphere(s, Ray(Vec3(0), Vec3(0, 0, -1)), 1e-4f, kInfinity, t));
  CHECK_NEAR(t, 4.0, 1e-5);
  // From inside: exit at distance 1.
  CHECK(intersect_sphere(s, Ray(Vec3(0, 0, -5), Vec3(1, 0, 0)), 1e-4f, kInfinity, t));
  CHECK_NEAR(t, 1.0, 1e-5);
  // Miss, sphere behind the ray, and tmax cut-off.
  CHECK(!intersect_sphere(s, Ray(Vec3(0, 2, 0), Vec3(0, 0, -1)), 1e-4f, kInfinity, t));
  CHECK(!intersect_sphere(s, Ray(Vec3(0), Vec3(0, 0, 1)), 1e-4f, kInfinity, t));
  CHECK(!intersect_sphere(s, Ray(Vec3(0), Vec3(0, 0, -1)), 1e-4f, 3.9f, t));
  // Grazing just inside the silhouette still hits.
  CHECK(intersect_sphere(s, Ray(Vec3(0, 0.999f, 0), Vec3(0, 0, -1)), 1e-4f, kInfinity, t));
}

TEST(core, ray_triangle) {
  const Triangle tri{Vec3(0, 0, -2), Vec3(1, 0, 0), Vec3(0, 1, 0), 0};
  float t = 0;
  CHECK(intersect_triangle(tri, Ray(Vec3(0.25f, 0.25f, 0), Vec3(0, 0, -1)), 1e-4f, kInfinity, t));
  CHECK_NEAR(t, 2.0, 1e-6);
  // Back face also hits (two-sided).
  CHECK(intersect_triangle(tri, Ray(Vec3(0.25f, 0.25f, -4), Vec3(0, 0, 1)), 1e-4f, kInfinity, t));
  CHECK_NEAR(t, 2.0, 1e-6);
  // Outside the hypotenuse and outside an edge.
  CHECK(!intersect_triangle(tri, Ray(Vec3(0.6f, 0.6f, 0), Vec3(0, 0, -1)), 1e-4f, kInfinity, t));
  CHECK(!intersect_triangle(tri, Ray(Vec3(-0.01f, 0.5f, 0), Vec3(0, 0, -1)), 1e-4f, kInfinity, t));
  // Exactly on an edge (u = 0) counts as a hit.
  CHECK(intersect_triangle(tri, Ray(Vec3(0.0f, 0.5f, 0), Vec3(0, 0, -1)), 1e-4f, kInfinity, t));
  // Parallel ray misses.
  CHECK(!intersect_triangle(tri, Ray(Vec3(0.25f, 0.25f, -2), Vec3(1, 0, 0)), 1e-4f, kInfinity, t));
}

TEST(core, ray_plane_and_quad) {
  const Plane pl{Vec3(0, 1, 0), -1.f, 0};
  float t = 0;
  CHECK(intersect_plane(pl, Ray(Vec3(0, 1, 0), Vec3(0, -1, 0)), 1e-4f, kInfinity, t));
  CHECK_NEAR(t, 2.0, 1e-6);
  CHECK(!intersect_plane(pl, Ray(Vec3(0, 1, 0), Vec3(1, 0, 0)), 1e-4f, kInfinity, t));

  SceneBuilder b("q");
  b.add_quad_light(Vec3(-1, 2, -1), Vec3(2, 0, 0), Vec3(0, 0, 2), Vec3(1));
  const Scene s = b.build();
  const QuadLight& q = s.lights[0];
  CHECK_NEAR(q.area, 4.0, 1e-6);
  CHECK_NEAR(q.normal.y, -1.0, 1e-6);
  CHECK(intersect_quad(q, Ray(Vec3(0.5f, 0, 0.5f), Vec3(0, 1, 0)), 1e-4f, kInfinity, t));
  CHECK_NEAR(t, 2.0, 1e-6);
  CHECK(!intersect_quad(q, Ray(Vec3(1.5f, 0, 0), Vec3(0, 1, 0)), 1e-4f, kInfinity, t));
}

TEST(core, closest_hit_picks_nearest_and_orients_normal) {
  SceneBuilder b("nearest");
  const uint32_t m = b.add_material(make_diffuse(Vec3(0.5f)));
  b.add_sphere(Vec3(0, 0, -10), 1.f, m);
  b.add_triangle(Vec3(-1, -1, -5), Vec3(1, -1, -5), Vec3(0, 1, -5), m);
  b.add_plane(Vec3(0, 0, 1), Vec3(0, 0, -20), m);
  const Scene s = b.build();
  const SceneView v = s.view();
  Hit h;
  CHECK(closest_hit(v, Ray(Vec3(0), Vec3(0, 0, -1)), 1e-4f, kInfinity, h));
  CHECK(h.kind == kPrimTriangle);
  CHECK_NEAR(h.t, 5.0, 1e-5);
  CHECK(h.front_face);            // cross(e1, e2) = +z faces the ray
  CHECK_NEAR(h.n.z, 1.0, 1e-6);   // normal faces the viewer
  // From behind the triangle the normal is flipped towards the ray.
  CHECK(closest_hit(v, Ray(Vec3(0, 0, -7), Vec3(0, 0, 1)), 1e-4f, kInfinity, h));
  CHECK(h.kind == kPrimTriangle && !h.front_face);
  CHECK_NEAR(h.n.z, -1.0, 1e-6);
  // Occlusion respects tmax.
  CHECK(occluded(v, Ray(Vec3(0), Vec3(0, 0, -1)), 1e-4f, 6.f));
  CHECK(!occluded(v, Ray(Vec3(0), Vec3(0, 0, -1)), 1e-4f, 4.f));
}

TEST(core, camera_rays) {
  const Camera c = Camera::look_at(Vec3(0, 0, 5), Vec3(0), Vec3(0, 1, 0), 60.f);
  const Ray center = c.generate(50.f, 50.f, 100, 100);
  CHECK_NEAR(center.dir.z, -1.0, 1e-6);
  // Top edge centre is half the vertical FOV above the axis.
  const Ray top = c.generate(50.f, 0.f, 100, 100);
  CHECK_NEAR(std::atan2(top.dir.y, -top.dir.z) * 180.0 / kPi, 30.0, 1e-3);
  // Mirror symmetry left/right.
  const Ray l = c.generate(0.f, 50.f, 100, 100), r = c.generate(100.f, 50.f, 100, 100);
  CHECK_NEAR(l.dir.x, -r.dir.x, 1e-6);
  // Camera-space conventions: forward maps to -z, depth along the view axis.
  CHECK_NEAR(c.to_camera_space(Vec3(0, 0, -1)).z, -1.0, 1e-6);
  CHECK_NEAR(c.view_depth(Vec3(3, 1, 0)), 5.0, 1e-5);
}

TEST(core, builtin_scenes_build) {
  for (const auto& name : builtin_scene_names()) {
    const Scene s = make_builtin_scene(name);
    CHECK_MSG(s.primitive_count() > 0, name);
    CHECK_MSG(s.name == name, name);
  }
  const Scene s3a = make_s3_triangles(500, 7), s3b = make_s3_triangles(500, 7), s3c = make_s3_triangles(500, 8);
  CHECK(s3a.triangles.size() == 500);
  CHECK(s3a.triangles[123].v0.x == s3b.triangles[123].v0.x);
  CHECK(s3a.triangles[123].v0.x != s3c.triangles[123].v0.x);
  bool threw = false;
  try {
    make_builtin_scene("no_such_scene");
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(core, scene_builder_validates_materials) {
  SceneBuilder b("bad");
  b.add_sphere(Vec3(0), 1.f, 3);
  bool threw = false;
  try {
    b.build();
  } catch (const std::exception&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(core, box_normals_point_outwards) {
  SceneBuilder b("box");
  const uint32_t m = b.add_material(make_diffuse(Vec3(0.5f)));
  b.add_box(Vec3(-1), Vec3(1), m, 30.f);
  const Scene s = b.build();
  CHECK(s.triangles.size() == 12);
  for (const Triangle& t : s.triangles) {
    const Vec3 centroid = t.v0 + (t.e1 + t.e2) / 3.f;
    CHECK(dot(cross(t.e1, t.e2), centroid) > 0.f);  // box centred at the origin
  }
}
