// Indexed triangle meshes: the common currency between inline JSON meshes and
// OBJ files (#32). A mesh is flattened into plain triangles through the
// SceneBuilder, so the BVH and both back ends see ordinary scene geometry.
#pragma once

#include <cstdint>
#include <vector>

#include "lumen/scene/scene.h"

namespace lumen {

struct MeshData {
  std::vector<Vec3> positions;
  std::vector<uint32_t> indices;  // three per triangle, counter-clockwise seen from outside
  size_t triangle_count() const { return indices.size() / 3; }
};

// Scale, then rotate about x, y and z (in that order, degrees), then translate.
struct MeshTransform {
  Vec3 scale{1.f, 1.f, 1.f};
  Vec3 rotate_degrees{0.f, 0.f, 0.f};
  Vec3 translate{0.f, 0.f, 0.f};

  Vec3 apply(const Vec3& p) const;
  // A mirroring transform (odd number of negative scale factors) reverses
  // winding; add_mesh() swaps two vertices to keep the outward side outward.
  bool flips_winding() const;
};

struct MeshAddResult {
  size_t added = 0;       // triangles appended to the scene
  size_t degenerate = 0;  // zero-area triangles skipped
};

// Appends the mesh to the builder. Throws std::runtime_error for an index out of range
// or an index count that is not a multiple of three.
MeshAddResult add_mesh(SceneBuilder& builder, const MeshData& mesh, uint32_t material,
                       const MeshTransform& transform = {});

}  // namespace lumen
