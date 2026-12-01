// Plain-old-data scene representation shared by host and device.
//
// The host owns the arrays (lumen::Scene, std::vector); the renderers see a
// SceneView of raw pointers, which the GPU back end re-points at device copies.
#pragma once

#include "lumen/core/camera.h"

namespace lumen {

enum MaterialType : uint32_t {
  kMatDiffuse = 0,   // Lambertian
  kMatMirror = 1,    // perfect specular reflection
  kMatGlass = 2,     // smooth dielectric (reflection + refraction)
  kMatEmissive = 3,  // area emitter that is not sampled by NEE
  kMatGlossy = 4,    // GGX microfacet reflection (stretch, FR-18)
};

struct Material {
  uint32_t type = kMatDiffuse;
  Vec3 albedo{0.8f, 0.8f, 0.8f};  // diffuse reflectance, specular tint, or glossy F0
  Vec3 emission{0.f, 0.f, 0.f};   // radiance, emissive only
  float ior = 1.5f;               // glass index of refraction
  float roughness = 0.f;          // glossy roughness in [0, 1]; GGX alpha = roughness^2
  Vec3 albedo2{0.f, 0.f, 0.f};    // second checker colour
  float checker_scale = 0.f;      // > 0: 3D checker between albedo and albedo2, tiles per unit
};

LUMEN_HDI bool is_delta_material(uint32_t type) { return type == kMatMirror || type == kMatGlass; }

// Reflectance at a surface point (evaluates the procedural checker).
LUMEN_HDI Vec3 material_albedo(const Material& m, const Vec3& p) {
  if (m.checker_scale <= 0.f) return m.albedo;
  const int ix = static_cast<int>(floorf(p.x * m.checker_scale));
  const int iy = static_cast<int>(floorf(p.y * m.checker_scale + 1e-3f));
  const int iz = static_cast<int>(floorf(p.z * m.checker_scale));
  return ((ix + iy + iz) & 1) ? m.albedo2 : m.albedo;
}

inline Material make_diffuse(const Vec3& albedo) {
  Material m;
  m.type = kMatDiffuse;
  m.albedo = albedo;
  return m;
}
inline Material make_checker(const Vec3& a, const Vec3& b, float tiles_per_unit) {
  Material m = make_diffuse(a);
  m.albedo2 = b;
  m.checker_scale = tiles_per_unit;
  return m;
}
inline Material make_mirror(const Vec3& tint = Vec3(1.f)) {
  Material m;
  m.type = kMatMirror;
  m.albedo = tint;
  return m;
}
inline Material make_glass(float ior = 1.5f, const Vec3& tint = Vec3(1.f)) {
  Material m;
  m.type = kMatGlass;
  m.albedo = tint;
  m.ior = ior;
  return m;
}
inline Material make_emissive(const Vec3& radiance) {
  Material m;
  m.type = kMatEmissive;
  m.albedo = Vec3(0.f);
  m.emission = radiance;
  return m;
}
inline Material make_glossy(const Vec3& f0, float roughness) {
  Material m;
  m.type = kMatGlossy;
  m.albedo = f0;
  m.roughness = roughness;
  return m;
}

struct Sphere {
  Vec3 center;
  float radius;
  uint32_t material;
};

// Infinite plane: points p with dot(normal, p) == offset. Two-sided.
struct Plane {
  Vec3 normal;
  float offset;
  uint32_t material;
};

// Triangle stored as v0 + edges for Moller-Trumbore. The outward (front)
// side is the direction of cross(e1, e2). 16-byte aligned (48 bytes) so the
// GPU can fetch it with three vector loads.
struct alignas(16) Triangle {
  Vec3 v0, e1, e2;
  uint32_t material;
};

// One-sided parallelogram area light: corner + s * edge_u + t * edge_v for
// s, t in [0, 1]; emits towards normal = normalize(cross(edge_u, edge_v)).
struct QuadLight {
  Vec3 corner, edge_u, edge_v;
  Vec3 normal;
  float area;
  Vec3 emission;
};

// Flattened BVH node (32 bytes), depth-first layout. Interior node: the left
// child is the next node in the array and `left_or_first` is the right child.
// Leaf: `count` > 0 triangles starting at `left_or_first`.
struct alignas(16) BvhNode {
  Vec3 bmin;
  uint32_t left_or_first;
  Vec3 bmax;
  uint32_t count;
};

struct SceneView {
  const Sphere* spheres = nullptr;
  uint32_t num_spheres = 0;
  const Plane* planes = nullptr;
  uint32_t num_planes = 0;
  const Triangle* triangles = nullptr;
  uint32_t num_triangles = 0;
  const QuadLight* lights = nullptr;
  uint32_t num_lights = 0;
  const Material* materials = nullptr;
  uint32_t num_materials = 0;
  // Triangle BVH. num_bvh_nodes == 0 means brute force. triangle_ids maps the
  // (BVH-ordered) triangle array back to authoring order; it breaks exact-t
  // ties so the BVH and brute force always report the same triangle.
  const BvhNode* bvh_nodes = nullptr;
  uint32_t num_bvh_nodes = 0;
  const uint32_t* triangle_ids = nullptr;
  Vec3 environment{0.f, 0.f, 0.f};  // constant radiance seen by escaping rays
  Camera camera;
};

}  // namespace lumen
