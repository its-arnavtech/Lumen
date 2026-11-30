#include "lumen/bvh/bvh.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>

namespace lumen {

namespace {

struct Aabb {
  Vec3 lo{kInfinity, kInfinity, kInfinity};
  Vec3 hi{-kInfinity, -kInfinity, -kInfinity};
  void grow(const Vec3& p) {
    lo = vmin(lo, p);
    hi = vmax(hi, p);
  }
  void grow(const Aabb& b) {
    lo = vmin(lo, b.lo);
    hi = vmax(hi, b.hi);
  }
  bool valid() const { return lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z; }
  float area() const {
    if (!valid()) return 0.f;
    const Vec3 d = hi - lo;
    return 2.f * (d.x * d.y + d.y * d.z + d.z * d.x);
  }
};

struct PrimRef {
  Aabb box;
  Vec3 centroid;
  uint32_t index;
};

Aabb triangle_box(const Triangle& t) {
  Aabb b;
  b.grow(t.v0);
  b.grow(t.v0 + t.e1);
  b.grow(t.v0 + t.e2);
  return b;
}

class Builder {
 public:
  Builder(const std::vector<Triangle>& tris, const BvhBuildOptions& o) : o_(o) {
    refs_.resize(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
      refs_[i].box = triangle_box(tris[i]);
      refs_[i].centroid = (refs_[i].box.lo + refs_[i].box.hi) * 0.5f;
      refs_[i].index = static_cast<uint32_t>(i);
    }
    nodes_.reserve(2 * tris.size());
    bin_box_.resize(o.bins);
    right_box_.resize(o.bins);
    bin_count_.resize(o.bins);
    right_count_.resize(o.bins);
  }

  Bvh run() {
    Bvh out;
    if (refs_.empty()) return out;
    build(0, static_cast<uint32_t>(refs_.size()), 0);
    out.nodes = std::move(nodes_);
    out.order.resize(refs_.size());
    for (size_t i = 0; i < refs_.size(); ++i) out.order[i] = refs_[i].index;
    out.stats = stats_;
    return out;
  }

 private:
  int bin_of(const PrimRef& r, int axis, float lo, float scale) const {
    int b = static_cast<int>((r.centroid[axis] - lo) * scale);
    return std::min(std::max(b, 0), o_.bins - 1);
  }

  void make_leaf(uint32_t idx, uint32_t begin, uint32_t end) {
    nodes_[idx].left_or_first = begin;
    nodes_[idx].count = end - begin;
    stats_.leaves++;
    stats_.max_leaf_size = std::max(stats_.max_leaf_size, end - begin);
  }

  uint32_t build(uint32_t begin, uint32_t end, int depth) {
    const uint32_t idx = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(BvhNode{});
    stats_.nodes++;
    stats_.max_depth = std::max(stats_.max_depth, static_cast<uint32_t>(depth));

    Aabb box, cbox;
    for (uint32_t i = begin; i < end; ++i) {
      box.grow(refs_[i].box);
      cbox.grow(refs_[i].centroid);
    }
    nodes_[idx].bmin = box.lo;
    nodes_[idx].bmax = box.hi;
    const uint32_t n = end - begin;
    if (n == 1 || depth >= o_.max_depth) {
      make_leaf(idx, begin, end);
      return idx;
    }

    // Binned SAH over the three axes.
    const int B = o_.bins;
    float best_cost = kInfinity;
    int best_axis = -1, best_split = 0;
    // Scratch bins are members: they are only used before recursing.
    std::vector<Aabb>& bin_box = bin_box_;
    std::vector<Aabb>& right_box = right_box_;
    std::vector<uint32_t>& bin_count = bin_count_;
    std::vector<uint32_t>& right_count = right_count_;
    for (int axis = 0; axis < 3; ++axis) {
      const float lo = cbox.lo[axis], extent = cbox.hi[axis] - lo;
      if (!(extent > 0.f)) continue;
      const float scale = static_cast<float>(B) / extent;
      std::fill(bin_box.begin(), bin_box.end(), Aabb{});
      std::fill(bin_count.begin(), bin_count.end(), 0u);
      for (uint32_t i = begin; i < end; ++i) {
        const int b = bin_of(refs_[i], axis, lo, scale);
        bin_box[b].grow(refs_[i].box);
        bin_count[b]++;
      }
      Aabb acc;
      uint32_t cnt = 0;
      for (int b = B - 1; b > 0; --b) {
        acc.grow(bin_box[b]);
        cnt += bin_count[b];
        right_box[b] = acc;
        right_count[b] = cnt;
      }
      acc = Aabb{};
      cnt = 0;
      for (int b = 0; b < B - 1; ++b) {  // split between bin b and b + 1
        acc.grow(bin_box[b]);
        cnt += bin_count[b];
        if (cnt == 0 || right_count[b + 1] == 0) continue;
        const float cost = cnt * acc.area() + right_count[b + 1] * right_box[b + 1].area();
        if (cost < best_cost) {
          best_cost = cost;
          best_axis = axis;
          best_split = b;
        }
      }
    }

    const float leaf_cost = o_.intersect_cost * static_cast<float>(n);
    const float parent_area = box.area();
    const float split_cost = best_axis >= 0
                                 ? o_.traversal_cost + o_.intersect_cost * best_cost / std::max(parent_area, 1e-30f)
                                 : kInfinity;
    if (n <= static_cast<uint32_t>(o_.max_leaf_size) && split_cost >= leaf_cost) {
      make_leaf(idx, begin, end);
      return idx;
    }

    uint32_t mid = begin + n / 2;
    if (best_axis >= 0) {
      const float lo = cbox.lo[best_axis];
      const float scale = static_cast<float>(B) / (cbox.hi[best_axis] - lo);
      auto it = std::partition(refs_.begin() + begin, refs_.begin() + end,
                               [&](const PrimRef& r) { return bin_of(r, best_axis, lo, scale) <= best_split; });
      mid = static_cast<uint32_t>(it - refs_.begin());
      if (mid == begin || mid == end) mid = begin + n / 2;  // cannot happen with non-empty sides, but stay safe
    }
    // best_axis < 0: every centroid coincides; split by index (object median).

    build(begin, mid, depth + 1);  // left child = idx + 1
    const uint32_t right = build(mid, end, depth + 1);
    nodes_[idx].left_or_first = right;
    nodes_[idx].count = 0;
    return idx;
  }

  const BvhBuildOptions& o_;
  std::vector<PrimRef> refs_;
  std::vector<BvhNode> nodes_;
  std::vector<Aabb> bin_box_, right_box_;
  std::vector<uint32_t> bin_count_, right_count_;
  BvhStats stats_;
};

}  // namespace

Bvh build_bvh(const std::vector<Triangle>& triangles, const BvhBuildOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  Builder b(triangles, options);
  Bvh bvh = b.run();
  bvh.stats.build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  bvh.stats.bytes = bvh.nodes.size() * sizeof(BvhNode) + bvh.order.size() * sizeof(uint32_t);
  if (!bvh.nodes.empty()) {
    Aabb root;
    root.grow(bvh.nodes[0].bmin);
    root.grow(bvh.nodes[0].bmax);
    const double root_area = std::max(root.area(), 1e-30f);
    double cost = 0;
    for (const BvhNode& n : bvh.nodes) {
      Aabb b;
      b.grow(n.bmin);
      b.grow(n.bmax);
      cost += (n.count ? options.intersect_cost * n.count : options.traversal_cost) * b.area() / root_area;
    }
    bvh.stats.sah_cost = cost;
  }
  return bvh;
}

std::string validate_bvh(const Bvh& bvh, const std::vector<Triangle>& tris) {
  if (bvh.nodes.empty()) return tris.empty() ? "" : "empty BVH for a non-empty triangle list";
  std::vector<int> seen(tris.size(), 0);
  struct Item {
    uint32_t node;
    uint32_t depth;
  };
  std::vector<Item> stack = {{0, 0}};
  auto contains = [](const BvhNode& outer, const Vec3& lo, const Vec3& hi) {
    return outer.bmin.x <= lo.x && outer.bmin.y <= lo.y && outer.bmin.z <= lo.z && outer.bmax.x >= hi.x &&
           outer.bmax.y >= hi.y && outer.bmax.z >= hi.z;
  };
  while (!stack.empty()) {
    const Item it = stack.back();
    stack.pop_back();
    if (it.node >= bvh.nodes.size()) return "node index out of range";
    if (it.depth >= 64) return "tree deeper than the traversal stack";
    const BvhNode& n = bvh.nodes[it.node];
    if (n.count > 0) {
      if (n.left_or_first + n.count > tris.size()) return "leaf range out of bounds";
      for (uint32_t i = n.left_or_first; i < n.left_or_first + n.count; ++i) {
        seen[i]++;
        const Aabb b = triangle_box(tris[i]);
        if (!contains(n, b.lo, b.hi)) return "triangle outside its leaf box at node " + std::to_string(it.node);
      }
    } else {
      const uint32_t l = it.node + 1, r = n.left_or_first;
      if (l >= bvh.nodes.size() || r >= bvh.nodes.size() || r <= l) return "bad child indices";
      if (!contains(n, bvh.nodes[l].bmin, bvh.nodes[l].bmax) || !contains(n, bvh.nodes[r].bmin, bvh.nodes[r].bmax))
        return "child box not inside parent at node " + std::to_string(it.node);
      stack.push_back({l, it.depth + 1});
      stack.push_back({r, it.depth + 1});
    }
  }
  for (size_t i = 0; i < seen.size(); ++i)
    if (seen[i] != 1) return "triangle " + std::to_string(i) + " referenced " + std::to_string(seen[i]) + " times";
  return "";
}

}  // namespace lumen
