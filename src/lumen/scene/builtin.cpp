#include "lumen/scene/builtin.h"

#include <cmath>
#include <stdexcept>

#include "lumen/core/rng.h"

namespace lumen {

std::vector<std::string> builtin_scene_names() {
  return {"s0_furnace", "s1_cornell", "s2_mirror_glass", "s3_triangles", "s4_unseen", "demo"};
}

bool is_builtin_scene(const std::string& name) {
  for (const auto& n : builtin_scene_names())
    if (n == name) return true;
  return false;
}

Scene make_builtin_scene(const std::string& name, const BuiltinOptions& opts) {
  if (name == "s0_furnace") return make_s0_furnace();
  if (name == "s1_cornell") return make_s1_cornell();
  if (name == "s2_mirror_glass") return make_s2_mirror_glass();
  if (name == "s3_triangles") return make_s3_triangles(opts.triangles, opts.seed);
  if (name == "s4_unseen") return make_s4_unseen();
  if (name == "demo") return make_demo();
  std::string known;
  for (const auto& n : builtin_scene_names()) known += " " + n;
  throw std::runtime_error("unknown built-in scene \"" + name + "\" (known:" + known + ")");
}

// S0: convex diffuse sphere, albedo 1, uniform environment of radiance 1.
// Every pixel must converge to exactly 1.0 (white-furnace test, PoC E1).
Scene make_s0_furnace() {
  SceneBuilder b("s0_furnace");
  const uint32_t white = b.add_material(make_diffuse(Vec3(1.f)));
  b.add_sphere(Vec3(0.f, 0.f, 0.f), 1.f, white);
  b.set_environment(Vec3(1.f));
  b.set_camera(Camera::look_at(Vec3(0.f, 0.f, 4.f), Vec3(0.f), Vec3(0.f, 1.f, 0.f), 40.f));
  OrbitSpec o;
  o.target = Vec3(0.f);
  o.radius = 4.f;
  b.set_orbit(o);
  return b.build();
}

// S1: Cornell-style box (x in [-1, 1], y in [0, 2], z in [-1, 1], open at +z),
// two diffuse spheres, one quad area light under the ceiling.
Scene make_s1_cornell() {
  SceneBuilder b("s1_cornell");
  const uint32_t white = b.add_material(make_diffuse(Vec3(0.73f, 0.73f, 0.73f)));
  const uint32_t red = b.add_material(make_diffuse(Vec3(0.65f, 0.05f, 0.05f)));
  const uint32_t green = b.add_material(make_diffuse(Vec3(0.12f, 0.45f, 0.15f)));
  const uint32_t blue = b.add_material(make_diffuse(Vec3(0.25f, 0.4f, 0.75f)));
  const uint32_t yellow = b.add_material(make_diffuse(Vec3(0.8f, 0.65f, 0.25f)));
  // Walls face into the box.
  b.add_quad(Vec3(-1, 0, 1), Vec3(2, 0, 0), Vec3(0, 0, -2), white);  // floor (+y)
  b.add_quad(Vec3(-1, 2, -1), Vec3(2, 0, 0), Vec3(0, 0, 2), white);  // ceiling (-y)
  b.add_quad(Vec3(-1, 0, -1), Vec3(2, 0, 0), Vec3(0, 2, 0), white);  // back (+z)
  b.add_quad(Vec3(-1, 0, 1), Vec3(0, 0, -2), Vec3(0, 2, 0), red);    // left (+x)
  b.add_quad(Vec3(1, 0, -1), Vec3(0, 0, 2), Vec3(0, 2, 0), green);   // right (-x)
  b.add_sphere(Vec3(-0.42f, 0.4f, -0.25f), 0.4f, blue);
  b.add_sphere(Vec3(0.45f, 0.32f, 0.3f), 0.32f, yellow);
  // Light just below the ceiling, emitting downwards: cross(u, v) = -y.
  b.add_quad_light(Vec3(-0.25f, 1.98f, -0.2f), Vec3(0.5f, 0, 0), Vec3(0, 0, 0.4f), Vec3(17.f, 13.f, 9.f));
  b.set_environment(Vec3(0.f));
  b.set_camera(Camera::look_at(Vec3(0.f, 1.f, 3.9f), Vec3(0.f, 1.f, 0.f), Vec3(0.f, 1.f, 0.f), 40.f));
  OrbitSpec o;
  o.target = Vec3(0.f, 1.f, 0.f);
  o.radius = 3.9f;
  o.height = 0.f;
  o.start_degrees = -12.f;
  o.sweep_degrees = 24.f;
  b.set_orbit(o);
  return b.build();
}

// S2: mirror and glass spheres on a checker floor, one area light.
Scene make_s2_mirror_glass() {
  SceneBuilder b("s2_mirror_glass");
  const uint32_t checker = b.add_material(make_checker(Vec3(0.8f, 0.8f, 0.8f), Vec3(0.15f, 0.15f, 0.18f), 2.f));
  const uint32_t mirror = b.add_material(make_mirror(Vec3(0.95f)));
  const uint32_t glass = b.add_material(make_glass(1.5f));
  const uint32_t red = b.add_material(make_diffuse(Vec3(0.7f, 0.15f, 0.1f)));
  b.add_plane(Vec3(0, 1, 0), Vec3(0, 0, 0), checker);
  b.add_sphere(Vec3(-0.85f, 0.7f, -0.2f), 0.7f, mirror);
  b.add_sphere(Vec3(0.85f, 0.7f, 0.35f), 0.7f, glass);
  b.add_sphere(Vec3(0.1f, 0.3f, -1.4f), 0.3f, red);
  // 1.5 x 1.5 light at y = 3 emitting downwards.
  b.add_quad_light(Vec3(-0.75f, 3.f, -0.75f), Vec3(1.5f, 0, 0), Vec3(0, 0, 1.5f), Vec3(9.f, 8.5f, 8.f));
  b.set_environment(Vec3(0.18f, 0.2f, 0.24f));
  b.set_camera(Camera::look_at(Vec3(0.f, 1.6f, 4.5f), Vec3(0.f, 0.6f, 0.f), Vec3(0.f, 1.f, 0.f), 40.f));
  OrbitSpec o;
  o.target = Vec3(0.f, 0.6f, 0.f);
  o.radius = 4.6f;
  o.height = 1.0f;
  o.start_degrees = 0.f;
  o.sweep_degrees = 360.f;
  b.set_orbit(o);
  return b.build();
}

// S3: `count` random small triangles in [-1, 1]^3 (fixed seed), for BVH scaling (PoC E4).
Scene make_s3_triangles(uint32_t count, uint32_t seed) {
  SceneBuilder b("s3_triangles");
  const uint32_t grey = b.add_material(make_diffuse(Vec3(0.7f)));
  const uint32_t floor_mat = b.add_material(make_diffuse(Vec3(0.5f)));
  // Triangle size shrinks with count so the box stays similarly filled.
  const float size = 1.5f / std::cbrt(static_cast<float>(count > 0 ? count : 1));
  uint32_t dim = 0;
  auto rnd = [&]() { return rand01(seed, 0x51ed270bu, dim++); };
  for (uint32_t i = 0; i < count; ++i) {
    const Vec3 c(2.f * rnd() - 1.f, 2.f * rnd() - 1.f, 2.f * rnd() - 1.f);
    Vec3 v[3];
    for (auto& p : v) p = c + Vec3(rnd() - 0.5f, rnd() - 0.5f, rnd() - 0.5f) * size;
    b.add_triangle(v[0], v[1], v[2], grey);
  }
  b.add_plane(Vec3(0, 1, 0), Vec3(0, -1.3f, 0), floor_mat);
  b.add_quad_light(Vec3(-1.f, 3.f, -1.f), Vec3(2.f, 0, 0), Vec3(0, 0, 2.f), Vec3(4.f));
  b.set_environment(Vec3(0.3f));
  b.set_camera(Camera::look_at(Vec3(0.f, 0.5f, 4.f), Vec3(0.f), Vec3(0.f, 1.f, 0.f), 45.f));
  OrbitSpec o;
  o.target = Vec3(0.f);
  o.radius = 4.f;
  o.height = 0.5f;
  b.set_orbit(o);
  return b.build();
}

std::vector<Ray> make_s3_probe_rays(uint32_t count, uint32_t seed) {
  std::vector<Ray> rays;
  rays.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    auto u = [&](uint32_t d) { return rand01(seed, i, d); };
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

// S4: unseen layout of coloured objects with two lights. Never used for training.
Scene make_s4_unseen() {
  SceneBuilder b("s4_unseen");
  const uint32_t floor_mat = b.add_material(make_diffuse(Vec3(0.6f, 0.55f, 0.5f)));
  const uint32_t wall = b.add_material(make_diffuse(Vec3(0.45f, 0.5f, 0.55f)));
  const uint32_t red = b.add_material(make_diffuse(Vec3(0.8f, 0.12f, 0.08f)));
  const uint32_t orange = b.add_material(make_diffuse(Vec3(0.9f, 0.5f, 0.1f)));
  const uint32_t blue = b.add_material(make_diffuse(Vec3(0.1f, 0.25f, 0.8f)));
  const uint32_t teal = b.add_material(make_diffuse(Vec3(0.1f, 0.6f, 0.55f)));
  const uint32_t mirror = b.add_material(make_mirror(Vec3(0.9f)));
  const uint32_t glass = b.add_material(make_glass(1.45f, Vec3(0.95f, 1.f, 0.95f)));
  b.add_plane(Vec3(0, 1, 0), Vec3(0, 0, 0), floor_mat);
  b.add_plane(Vec3(0, 0, 1), Vec3(0, 0, -2.5f), wall);
  b.add_sphere(Vec3(-1.3f, 0.55f, -0.3f), 0.55f, red);
  b.add_box(Vec3(-0.1f, 0.f, -1.2f), Vec3(0.7f, 1.1f, -0.4f), orange, 25.f);
  b.add_sphere(Vec3(1.35f, 0.35f, 0.5f), 0.35f, blue);
  b.add_box(Vec3(-0.6f, 0.f, 0.4f), Vec3(-0.2f, 0.4f, 0.8f), teal, -15.f);
  b.add_sphere(Vec3(0.35f, 0.3f, 0.9f), 0.3f, mirror);
  b.add_sphere(Vec3(1.2f, 0.45f, -0.9f), 0.45f, glass);
  // Warm key light (left) and cool fill light (right), both facing down.
  b.add_quad_light(Vec3(-2.2f, 2.6f, -0.6f), Vec3(0.9f, 0, 0), Vec3(0, 0, 0.9f), Vec3(14.f, 10.f, 6.f));
  b.add_quad_light(Vec3(1.6f, 2.2f, 0.4f), Vec3(0.6f, 0, 0), Vec3(0, 0, 0.6f), Vec3(5.f, 7.f, 11.f));
  b.set_environment(Vec3(0.03f, 0.03f, 0.04f));
  b.set_camera(Camera::look_at(Vec3(0.f, 1.4f, 4.2f), Vec3(0.f, 0.5f, 0.f), Vec3(0.f, 1.f, 0.f), 42.f));
  OrbitSpec o;
  o.target = Vec3(0.f, 0.5f, 0.f);
  o.radius = 4.3f;
  o.height = 0.9f;
  o.start_degrees = -40.f;
  o.sweep_degrees = 80.f;
  o.vfov_degrees = 42.f;
  b.set_orbit(o);
  return b.build();
}

// Demo scene (G5, #40): a mirror ball and a glass ball among coloured objects
// on a checker floor, lit by one large soft key light and a small rim light.
// Built for the three-minute class story: the mirror and glass make the 1-spp
// noise dramatic (caustics, reflections), the coloured diffuse objects show
// colour bleeding, and the glossy sphere shows highlights the denoiser must keep.
Scene make_demo() {
  SceneBuilder b("demo");
  const uint32_t floor_mat = b.add_material(make_checker(Vec3(0.75f, 0.75f, 0.72f), Vec3(0.22f, 0.24f, 0.28f), 1.5f));
  const uint32_t backdrop = b.add_material(make_diffuse(Vec3(0.55f, 0.57f, 0.6f)));
  const uint32_t mirror = b.add_material(make_mirror(Vec3(0.95f)));
  const uint32_t glass = b.add_material(make_glass(1.5f));
  const uint32_t red = b.add_material(make_diffuse(Vec3(0.8f, 0.1f, 0.08f)));
  const uint32_t blue = b.add_material(make_diffuse(Vec3(0.1f, 0.25f, 0.8f)));
  const uint32_t yellow = b.add_material(make_diffuse(Vec3(0.85f, 0.7f, 0.15f)));
  const uint32_t green = b.add_material(make_diffuse(Vec3(0.15f, 0.6f, 0.25f)));
  const uint32_t gold = b.add_material(make_glossy(Vec3(1.0f, 0.78f, 0.34f), 0.35f));
  b.add_plane(Vec3(0, 1, 0), Vec3(0, 0, 0), floor_mat);
  b.add_plane(Vec3(0, 0, 1), Vec3(0, 0, -3.5f), backdrop);
  b.add_sphere(Vec3(-1.25f, 0.75f, -0.45f), 0.75f, mirror);  // the mirror ball
  b.add_sphere(Vec3(0.95f, 0.7f, 0.15f), 0.7f, glass);       // the glass ball
  b.add_sphere(Vec3(-0.1f, 0.35f, 1.25f), 0.35f, red);
  b.add_sphere(Vec3(2.15f, 0.45f, -1.3f), 0.45f, gold);
  b.add_box(Vec3(-2.9f, 0.f, -2.2f), Vec3(-2.2f, 1.2f, -1.5f), blue, 20.f);
  b.add_box(Vec3(-0.45f, 0.f, -2.4f), Vec3(0.25f, 0.7f, -1.7f), yellow, -25.f);
  b.add_box(Vec3(1.45f, 0.f, 1.05f), Vec3(1.85f, 0.4f, 1.45f), green, 15.f);
  // Soft key light above-left and a small warm rim light above-right, both out of frame.
  b.add_quad_light(Vec3(-1.9f, 3.6f, -0.7f), Vec3(1.8f, 0, 0), Vec3(0, 0, 1.4f), Vec3(8.f, 7.7f, 7.2f));
  b.add_quad_light(Vec3(2.6f, 3.9f, -1.9f), Vec3(0.8f, 0, 0), Vec3(0, 0, 0.6f), Vec3(12.f, 8.f, 4.5f));
  b.set_environment(Vec3(0.12f, 0.14f, 0.18f));
  b.set_camera(Camera::look_at(Vec3(0.f, 1.9f, 6.2f), Vec3(0.f, 0.6f, -0.2f), Vec3(0, 1, 0), 40.f));
  OrbitSpec o;
  o.target = Vec3(0.f, 0.6f, -0.2f);
  o.radius = 6.4f;
  o.height = 1.3f;
  o.start_degrees = -35.f;
  o.sweep_degrees = 70.f;
  b.set_orbit(o);
  return b.build();
}

}  // namespace lumen
