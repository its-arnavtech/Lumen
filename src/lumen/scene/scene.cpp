#include "lumen/scene/scene.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace lumen {

Camera OrbitSpec::camera_at(int index, int count) const {
  const float frac = count > 1 ? static_cast<float>(index) / static_cast<float>(count - (sweep_degrees >= 360.f ? 0 : 1))
                               : 0.f;
  const float phi = (start_degrees + frac * sweep_degrees) * kPi / 180.f;
  const Vec3 pos = target + Vec3(radius * std::sin(phi), height, radius * std::cos(phi));
  return Camera::look_at(pos, target, Vec3(0.f, 1.f, 0.f), vfov_degrees);
}

void Scene::build_bvh(const BvhBuildOptions& options) {
  Bvh bvh = lumen::build_bvh(triangles, options);
  std::vector<Triangle> ordered(triangles.size());
  std::vector<uint32_t> ids(triangles.size());
  for (size_t i = 0; i < bvh.order.size(); ++i) {
    ordered[i] = triangles[bvh.order[i]];
    ids[i] = triangle_ids.empty() ? bvh.order[i] : triangle_ids[bvh.order[i]];
  }
  triangles = std::move(ordered);
  triangle_ids = std::move(ids);
  bvh_nodes = std::move(bvh.nodes);
  bvh_stats = bvh.stats;
}

SceneView Scene::view(bool use_bvh) const {
  SceneView v;
  v.spheres = spheres.data();
  v.num_spheres = static_cast<uint32_t>(spheres.size());
  v.planes = planes.data();
  v.num_planes = static_cast<uint32_t>(planes.size());
  v.triangles = triangles.data();
  v.num_triangles = static_cast<uint32_t>(triangles.size());
  v.lights = lights.data();
  v.num_lights = static_cast<uint32_t>(lights.size());
  v.materials = materials.data();
  v.num_materials = static_cast<uint32_t>(materials.size());
  v.triangle_ids = triangle_ids.empty() ? nullptr : triangle_ids.data();
  if (use_bvh && !bvh_nodes.empty()) {
    v.bvh_nodes = bvh_nodes.data();
    v.num_bvh_nodes = static_cast<uint32_t>(bvh_nodes.size());
  }
  v.environment = environment;
  v.camera = camera;
  return v;
}

SceneBuilder::SceneBuilder(std::string name) { scene_.name = std::move(name); }

uint32_t SceneBuilder::add_material(const Material& m) {
  scene_.materials.push_back(m);
  return static_cast<uint32_t>(scene_.materials.size() - 1);
}

void SceneBuilder::add_sphere(const Vec3& center, float radius, uint32_t material) {
  scene_.spheres.push_back({center, radius, material});
}

void SceneBuilder::add_plane(const Vec3& normal, const Vec3& point, uint32_t material) {
  const Vec3 n = normalize(normal);
  scene_.planes.push_back({n, dot(n, point), material});
}

void SceneBuilder::add_plane_offset(const Vec3& unit_normal, float offset, uint32_t material) {
  scene_.planes.push_back({unit_normal, offset, material});
}

void SceneBuilder::add_triangle(const Vec3& a, const Vec3& b, const Vec3& c, uint32_t material) {
  scene_.triangles.push_back({a, b - a, c - a, material});
}

void SceneBuilder::add_triangle_edges(const Vec3& v0, const Vec3& e1, const Vec3& e2, uint32_t material) {
  scene_.triangles.push_back({v0, e1, e2, material});
}

void SceneBuilder::add_quad(const Vec3& corner, const Vec3& u, const Vec3& v, uint32_t material) {
  add_triangle(corner, corner + u, corner + u + v, material);
  add_triangle(corner, corner + u + v, corner + v, material);
}

void SceneBuilder::add_box(const Vec3& lo, const Vec3& hi, uint32_t material, float rotate_y_degrees) {
  const Vec3 c = (lo + hi) * 0.5f;
  const float a = rotate_y_degrees * kPi / 180.f;
  const float ca = std::cos(a), sa = std::sin(a);
  auto P = [&](float x, float y, float z) {
    const Vec3 d = Vec3(x, y, z) - c;
    return c + Vec3(ca * d.x + sa * d.z, d.y, -sa * d.x + ca * d.z);
  };
  const Vec3 p000 = P(lo.x, lo.y, lo.z), p100 = P(hi.x, lo.y, lo.z), p010 = P(lo.x, hi.y, lo.z),
             p110 = P(hi.x, hi.y, lo.z), p001 = P(lo.x, lo.y, hi.z), p101 = P(hi.x, lo.y, hi.z),
             p011 = P(lo.x, hi.y, hi.z), p111 = P(hi.x, hi.y, hi.z);
  // Each face: corner, u, v with cross(u, v) pointing outwards.
  add_quad(p001, p101 - p001, p011 - p001, material);  // +z
  add_quad(p100, p000 - p100, p110 - p100, material);  // -z
  add_quad(p101, p100 - p101, p111 - p101, material);  // +x
  add_quad(p000, p001 - p000, p010 - p000, material);  // -x
  add_quad(p011, p111 - p011, p010 - p011, material);  // +y
  add_quad(p000, p100 - p000, p001 - p000, material);  // -y
}

void SceneBuilder::add_quad_light(const Vec3& corner, const Vec3& u, const Vec3& v, const Vec3& emission) {
  const Vec3 nn = cross(u, v);
  const float area = length(nn);
  scene_.lights.push_back({corner, u, v, nn / area, area, emission});
}

void SceneBuilder::set_environment(const Vec3& radiance) { scene_.environment = radiance; }
void SceneBuilder::set_camera(const Camera& camera) { scene_.camera = camera; }
void SceneBuilder::set_orbit(const OrbitSpec& orbit) { scene_.orbit = orbit; }

Scene SceneBuilder::build() {
  const uint32_t nm = static_cast<uint32_t>(scene_.materials.size());
  auto check = [&](uint32_t m, const char* what, size_t i) {
    if (m >= nm)
      throw std::runtime_error("scene '" + scene_.name + "': " + what + " " + std::to_string(i) +
                               " uses material " + std::to_string(m) + " but only " + std::to_string(nm) +
                               " materials exist");
  };
  for (size_t i = 0; i < scene_.spheres.size(); ++i) {
    check(scene_.spheres[i].material, "sphere", i);
    if (!(scene_.spheres[i].radius > 0.f)) throw std::runtime_error("scene '" + scene_.name + "': sphere radius must be > 0");
  }
  for (size_t i = 0; i < scene_.planes.size(); ++i) check(scene_.planes[i].material, "plane", i);
  for (size_t i = 0; i < scene_.triangles.size(); ++i) check(scene_.triangles[i].material, "triangle", i);
  for (const QuadLight& l : scene_.lights) {
    if (!(l.area > 0.f)) throw std::runtime_error("scene '" + scene_.name + "': degenerate area light");
    if (l.emission.x < 0.f || l.emission.y < 0.f || l.emission.z < 0.f)
      throw std::runtime_error("scene '" + scene_.name + "': negative light emission");
  }
  return scene_;
}

}  // namespace lumen
