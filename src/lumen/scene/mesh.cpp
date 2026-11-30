#include "lumen/scene/mesh.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace lumen {

Vec3 MeshTransform::apply(const Vec3& p) const {
  Vec3 v(p.x * scale.x, p.y * scale.y, p.z * scale.z);
  if (rotate_degrees.x != 0.f) {
    const float a = rotate_degrees.x * kPi / 180.f, c = std::cos(a), s = std::sin(a);
    v = Vec3(v.x, c * v.y - s * v.z, s * v.y + c * v.z);
  }
  if (rotate_degrees.y != 0.f) {
    const float a = rotate_degrees.y * kPi / 180.f, c = std::cos(a), s = std::sin(a);
    v = Vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
  }
  if (rotate_degrees.z != 0.f) {
    const float a = rotate_degrees.z * kPi / 180.f, c = std::cos(a), s = std::sin(a);
    v = Vec3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
  }
  return v + translate;
}

bool MeshTransform::flips_winding() const {
  int negative = 0;
  for (int i = 0; i < 3; ++i)
    if (scale[i] < 0.f) ++negative;
  return (negative & 1) != 0;
}

MeshAddResult add_mesh(SceneBuilder& builder, const MeshData& mesh, uint32_t material, const MeshTransform& transform) {
  if (mesh.indices.size() % 3 != 0)
    throw std::runtime_error("mesh index count " + std::to_string(mesh.indices.size()) + " is not a multiple of 3");
  const uint32_t n = static_cast<uint32_t>(mesh.positions.size());
  for (size_t i = 0; i < mesh.indices.size(); ++i)
    if (mesh.indices[i] >= n)
      throw std::runtime_error("mesh index " + std::to_string(mesh.indices[i]) + " is out of range (the mesh has " +
                               std::to_string(n) + " vertices)");
  std::vector<Vec3> p(mesh.positions.size());
  for (size_t i = 0; i < p.size(); ++i) p[i] = transform.apply(mesh.positions[i]);
  const bool flip = transform.flips_winding();
  MeshAddResult r;
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
    const Vec3 a = p[mesh.indices[t]];
    Vec3 b = p[mesh.indices[t + 1]];
    Vec3 c = p[mesh.indices[t + 2]];
    if (flip) std::swap(b, c);
    const Vec3 nrm = cross(b - a, c - a);
    if (!(dot(nrm, nrm) > 0.f) || !is_finite(nrm)) {
      ++r.degenerate;
      continue;
    }
    builder.add_triangle(a, b, c, material);
    ++r.added;
  }
  return r;
}

}  // namespace lumen
