// Host-side scene container and builder.
#pragma once

#include <string>
#include <vector>

#include "lumen/bvh/bvh.h"
#include "lumen/core/scene_types.h"

namespace lumen {

// Camera path used by the dataset generator: the camera orbits `target` at
// `radius` around the world +y axis, `height` above the target, sweeping
// `sweep_degrees` starting at `start_degrees` (0 degrees = on the +z axis).
struct OrbitSpec {
  Vec3 target{0.f, 0.f, 0.f};
  float radius = 4.f;
  float height = 0.f;
  float start_degrees = 0.f;
  float sweep_degrees = 360.f;
  float vfov_degrees = 40.f;

  // Camera for frame `index` of `count` frames along the path.
  Camera camera_at(int index, int count) const;
};

class Scene {
 public:
  std::string name;
  std::vector<Material> materials;
  std::vector<Sphere> spheres;
  std::vector<Plane> planes;
  std::vector<Triangle> triangles;
  std::vector<QuadLight> lights;
  Vec3 environment{0.f, 0.f, 0.f};
  Camera camera;
  OrbitSpec orbit;

  // Triangle BVH (empty until build_bvh()). Building reorders `triangles`;
  // triangle_ids[i] is the authoring-order index of triangles[i].
  std::vector<BvhNode> bvh_nodes;
  std::vector<uint32_t> triangle_ids;
  BvhStats bvh_stats;

  void build_bvh(const BvhBuildOptions& options = {});
  bool has_bvh() const { return !bvh_nodes.empty(); }

  // Non-owning view for the renderers; valid while this Scene is alive and
  // unmodified. use_bvh = false forces brute-force triangle intersection.
  SceneView view(bool use_bvh = true) const;

  size_t primitive_count() const { return spheres.size() + planes.size() + triangles.size() + lights.size(); }
};

class SceneBuilder {
 public:
  explicit SceneBuilder(std::string name);

  uint32_t add_material(const Material& m);
  void add_sphere(const Vec3& center, float radius, uint32_t material);
  void add_plane(const Vec3& normal, const Vec3& point, uint32_t material);
  void add_triangle(const Vec3& a, const Vec3& b, const Vec3& c, uint32_t material);
  // Triangle from its stored form (v0 and the two edges); exact, so a scene
  // that was exported with its edges reloads bit for bit.
  void add_triangle_edges(const Vec3& v0, const Vec3& e1, const Vec3& e2, uint32_t material);
  // Plane from a unit normal and its offset (dot(normal, p) == offset), stored as given.
  void add_plane_offset(const Vec3& unit_normal, float offset, uint32_t material);
  // Parallelogram as two triangles; the front side faces cross(u, v).
  void add_quad(const Vec3& corner, const Vec3& u, const Vec3& v, uint32_t material);
  // Axis-aligned box (12 triangles, outward normals), optionally rotated about
  // its vertical centre axis.
  void add_box(const Vec3& lo, const Vec3& hi, uint32_t material, float rotate_y_degrees = 0.f);
  // One-sided area light emitting towards cross(u, v).
  void add_quad_light(const Vec3& corner, const Vec3& u, const Vec3& v, const Vec3& emission);
  void set_environment(const Vec3& radiance);
  void set_camera(const Camera& camera);
  void set_orbit(const OrbitSpec& orbit);

  // Validates indices and returns the scene. Throws std::runtime_error on error.
  Scene build();

 private:
  Scene scene_;
};

}  // namespace lumen
