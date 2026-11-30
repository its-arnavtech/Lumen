// BVH construction on the host (FR-5). Traversal lives in the shared core
// (lumen/core/intersect.h) so the CPU and GPU back ends walk the same tree.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lumen/core/scene_types.h"

namespace lumen {

struct BvhBuildOptions {
  int bins = 16;                // SAH bins per axis
  int max_leaf_size = 4;        // leaves never hold more than this unless depth runs out
  float traversal_cost = 1.0f;  // SAH cost of visiting a node, relative to
  float intersect_cost = 1.0f;  // the cost of one ray-triangle test
  int max_depth = 60;           // must stay below kBvhStackSize (64)
};

struct BvhStats {
  uint32_t nodes = 0;
  uint32_t leaves = 0;
  uint32_t max_depth = 0;
  uint32_t max_leaf_size = 0;
  double build_ms = 0.0;
  size_t bytes = 0;      // nodes + triangle id table
  double sah_cost = 0.0; // expected cost per ray relative to one triangle test
};

struct Bvh {
  std::vector<BvhNode> nodes;
  // order[i] = index (in the input array) of the i-th triangle in BVH order.
  std::vector<uint32_t> order;
  BvhStats stats;
};

// Binned-SAH build over the triangles. Empty input gives an empty BVH.
Bvh build_bvh(const std::vector<Triangle>& triangles, const BvhBuildOptions& options = {});

// Structural self-check (bounds containment, every triangle in exactly one
// leaf, depth limit). Returns an empty string when valid, else a description.
std::string validate_bvh(const Bvh& bvh, const std::vector<Triangle>& triangles_in_bvh_order);

}  // namespace lumen
