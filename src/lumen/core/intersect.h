// Ray-primitive intersection and scene queries (closest hit, occlusion).
#pragma once

#include "lumen/core/scene_types.h"

namespace lumen {

enum PrimKind : uint32_t {
  kPrimNone = 0,
  kPrimSphere = 1,
  kPrimPlane = 2,
  kPrimTriangle = 3,
  kPrimLight = 4,
};

constexpr uint32_t kInvalidIndex = 0xffffffffu;

struct Hit {
  float t = kInfinity;
  Vec3 p;              // hit point
  Vec3 n;              // unit geometric normal, flipped to face the incoming ray
  bool front_face = true;  // true if the ray hit the outward side
  uint32_t kind = kPrimNone;
  uint32_t index = kInvalidIndex;     // index into the array of that primitive kind
  uint32_t material = kInvalidIndex;  // kInvalidIndex for lights
};

// --- primitives -------------------------------------------------------------

// Nearest root of |o + t d - c| = r inside (tmin, tmax). Uses the numerically
// robust discriminant from Ray Tracing Gems ch. 7 (d must be unit length).
LUMEN_HDI bool intersect_sphere(const Sphere& s, const Ray& r, float tmin, float tmax, float& t) {
  const Vec3 oc = r.origin - s.center;
  const float b = dot(oc, r.dir);
  const Vec3 l = oc - r.dir * b;
  const float disc = s.radius * s.radius - dot(l, l);
  if (disc < 0.f) return false;
  const float sq = sqrtf(disc);
  const float t0 = -b - sq;
  if (t0 > tmin && t0 < tmax) {
    t = t0;
    return true;
  }
  const float t1 = -b + sq;
  if (t1 > tmin && t1 < tmax) {
    t = t1;
    return true;
  }
  return false;
}

LUMEN_HDI bool intersect_plane(const Plane& pl, const Ray& r, float tmin, float tmax, float& t) {
  const float denom = dot(pl.normal, r.dir);
  if (fabsf(denom) < 1e-9f) return false;
  const float tt = (pl.offset - dot(pl.normal, r.origin)) / denom;
  if (tt <= tmin || tt >= tmax) return false;
  t = tt;
  return true;
}

// Moller-Trumbore, two-sided. Edges inclusive.
LUMEN_HDI bool intersect_triangle(const Triangle& tri, const Ray& r, float tmin, float tmax, float& t) {
  const Vec3 pvec = cross(r.dir, tri.e2);
  const float det = dot(tri.e1, pvec);
  if (fabsf(det) < 1e-14f) return false;
  const float inv_det = 1.f / det;
  const Vec3 tvec = r.origin - tri.v0;
  const float u = dot(tvec, pvec) * inv_det;
  if (u < 0.f || u > 1.f) return false;
  const Vec3 qvec = cross(tvec, tri.e1);
  const float v = dot(r.dir, qvec) * inv_det;
  if (v < 0.f || u + v > 1.f) return false;
  const float tt = dot(tri.e2, qvec) * inv_det;
  if (tt <= tmin || tt >= tmax) return false;
  t = tt;
  return true;
}

// Parallelogram (both sides are opaque; only the front emits).
LUMEN_HDI bool intersect_quad(const QuadLight& q, const Ray& r, float tmin, float tmax, float& t) {
  const float denom = dot(q.normal, r.dir);
  if (fabsf(denom) < 1e-9f) return false;
  const float tt = dot(q.corner - r.origin, q.normal) / denom;
  if (tt <= tmin || tt >= tmax) return false;
  const Vec3 rel = r.at(tt) - q.corner;
  const Vec3 nn = cross(q.edge_u, q.edge_v);
  const Vec3 w = nn / dot(nn, nn);
  const float a = dot(w, cross(rel, q.edge_v));
  const float b = dot(w, cross(q.edge_u, rel));
  if (a < 0.f || a > 1.f || b < 0.f || b > 1.f) return false;
  t = tt;
  return true;
}

// --- scene queries ----------------------------------------------------------

// --- triangles: brute force and BVH -----------------------------------------

// Node and triangle fetches. On the GPU they go through the read-only data
// cache as 16-byte vector loads (#27); define LUMEN_GPU_SIMPLE_LOADS to get
// plain loads (the simple reference path kept for debugging, PDD R2).
LUMEN_HDI BvhNode load_node(const BvhNode* nodes, uint32_t i) {
#if defined(__CUDA_ARCH__) && !defined(LUMEN_GPU_SIMPLE_LOADS)
  const float4* p = reinterpret_cast<const float4*>(nodes + i);
  const float4 a = __ldg(p), b = __ldg(p + 1);
  BvhNode n;
  n.bmin = Vec3(a.x, a.y, a.z);
  n.left_or_first = __float_as_uint(a.w);
  n.bmax = Vec3(b.x, b.y, b.z);
  n.count = __float_as_uint(b.w);
  return n;
#else
  return nodes[i];
#endif
}

LUMEN_HDI Triangle load_triangle(const Triangle* tris, uint32_t i) {
#if defined(__CUDA_ARCH__) && !defined(LUMEN_GPU_SIMPLE_LOADS)
  const float4* p = reinterpret_cast<const float4*>(tris + i);
  const float4 a = __ldg(p), b = __ldg(p + 1), c = __ldg(p + 2);
  Triangle t;
  t.v0 = Vec3(a.x, a.y, a.z);
  t.e1 = Vec3(a.w, b.x, b.y);
  t.e2 = Vec3(b.z, b.w, c.x);
  t.material = __float_as_uint(c.y);
  return t;
#else
  return tris[i];
#endif
}

LUMEN_HDI uint32_t triangle_id(const SceneView& s, uint32_t i) { return s.triangle_ids ? s.triangle_ids[i] : i; }

// Closest-hit ordering shared by brute force and the BVH: smaller t wins, an
// exact tie goes to the smaller authoring-order id. Both paths therefore pick
// the same triangle on every ray (PoC E4 requires identical hit IDs).
LUMEN_HDI bool closer(float t, uint32_t id, float best_t, uint32_t best_id) {
  return t < best_t || (t == best_t && id < best_id);
}

// Admits t == tmax so exact ties reach the id rule.
LUMEN_HDI float tie_bound(float tmax) { return tmax * 1.0000001f + 1e-30f; }

// Brute-force closest triangle; on entry tmax bounds the search, on exit it
// holds the hit distance. This loop is also the E4 reference.
LUMEN_HDI bool closest_triangle_brute(const SceneView& s, const Ray& r, float tmin, float& tmax, uint32_t& best) {
  bool found = false;
  uint32_t best_id = kInvalidIndex;
  for (uint32_t i = 0; i < s.num_triangles; ++i) {
    float t;
    if (intersect_triangle(s.triangles[i], r, tmin, tie_bound(tmax), t)) {
      const uint32_t id = triangle_id(s, i);
      if (t < tmax || (found && closer(t, id, tmax, best_id))) {
        tmax = t;
        best = i;
        best_id = id;
        found = true;
      }
    }
  }
  return found;
}

// Slab test against [tmin, tmax]; tnear receives the entry distance. The far
// distance is padded by a few ulps so boxes that exactly bound a triangle
// never lose it to rounding (robust traversal as in PBRT).
LUMEN_HDI bool intersect_aabb(const Vec3& bmin, const Vec3& bmax, const Vec3& o, const Vec3& inv_d, float tmin, float tmax,
                              float& tnear) {
  const float tx1 = (bmin.x - o.x) * inv_d.x, tx2 = (bmax.x - o.x) * inv_d.x;
  const float ty1 = (bmin.y - o.y) * inv_d.y, ty2 = (bmax.y - o.y) * inv_d.y;
  const float tz1 = (bmin.z - o.z) * inv_d.z, tz2 = (bmax.z - o.z) * inv_d.z;
  const float t0 = max_f(max_f(min_f(tx1, tx2), min_f(ty1, ty2)), max_f(min_f(tz1, tz2), tmin));
  float t1 = min_f(min_f(max_f(tx1, tx2), max_f(ty1, ty2)), min_f(max_f(tz1, tz2), tmax));
  t1 *= 1.0000004f;
  tnear = t0;
  return t0 <= t1;
}

constexpr int kBvhStackSize = 64;  // the builder caps the tree depth below this

// Reciprocal direction without infinities (avoids 0 * inf = NaN in the slab test).
LUMEN_HDI Vec3 safe_inverse(const Vec3& d) {
  const float e = 1e-30f;
  return Vec3(1.f / (fabsf(d.x) > e ? d.x : copysignf(e, d.x)), 1.f / (fabsf(d.y) > e ? d.y : copysignf(e, d.y)),
              1.f / (fabsf(d.z) > e ? d.z : copysignf(e, d.z)));
}

// Ordered (near child first) traversal with a short stack. Each pushed far
// child carries its box entry distance, so subtrees that start beyond the
// current closest hit are dropped on pop without touching memory.
LUMEN_HDI bool closest_triangle_bvh(const SceneView& s, const Ray& r, float tmin, float& tmax, uint32_t& best) {
  const Vec3 inv_d = safe_inverse(r.dir);
  const BvhNode* nodes = s.bvh_nodes;
  float tn;
  BvhNode n = load_node(nodes, 0);
  if (!intersect_aabb(n.bmin, n.bmax, r.origin, inv_d, tmin, tmax, tn)) return false;
  uint32_t node = 0;
  uint32_t stack_node[kBvhStackSize];
  float stack_t[kBvhStackSize];
  int sp = 0;
  bool found = false;
  uint32_t best_id = kInvalidIndex;
  for (;;) {
    if (n.count > 0) {
      for (uint32_t i = n.left_or_first; i < n.left_or_first + n.count; ++i) {
        float t;
        if (intersect_triangle(load_triangle(s.triangles, i), r, tmin, tie_bound(tmax), t)) {
          const uint32_t id = triangle_id(s, i);
          if (t < tmax || (found && closer(t, id, tmax, best_id))) {
            tmax = t;
            best = i;
            best_id = id;
            found = true;
          }
        }
      }
    } else {
      uint32_t near_child = node + 1, far_child = n.left_or_first;
      BvhNode cn = load_node(nodes, near_child), cf = load_node(nodes, far_child);
      float t_near, t_far;
      const bool hit_near = intersect_aabb(cn.bmin, cn.bmax, r.origin, inv_d, tmin, tmax, t_near);
      const bool hit_far = intersect_aabb(cf.bmin, cf.bmax, r.origin, inv_d, tmin, tmax, t_far);
      if (hit_near && hit_far) {
        if (t_far < t_near) {
          const uint32_t ti = near_child;
          near_child = far_child;
          far_child = ti;
          const float tt = t_near;
          t_near = t_far;
          t_far = tt;
          const BvhNode tmp = cn;
          cn = cf;
          cf = tmp;
        }
        stack_node[sp] = far_child;
        stack_t[sp] = t_far;
        ++sp;
        node = near_child;
        n = cn;
        continue;
      }
      if (hit_near || hit_far) {
        node = hit_near ? near_child : far_child;
        n = hit_near ? cn : cf;
        continue;
      }
    }
    // Pop the next subtree that can still hold a closer hit. Equality is kept
    // (<=) so exact ties still reach the id rule.
    bool next = false;
    while (sp > 0) {
      --sp;
      if (stack_t[sp] <= tmax) {
        node = stack_node[sp];
        n = load_node(nodes, node);
        next = true;
        break;
      }
    }
    if (!next) break;
  }
  return found;
}

// Any-hit traversal for shadow rays (no ordering, early exit).
LUMEN_HDI bool any_triangle_bvh(const SceneView& s, const Ray& r, float tmin, float tmax) {
  const Vec3 inv_d = safe_inverse(r.dir);
  const BvhNode* nodes = s.bvh_nodes;
  uint32_t stack[kBvhStackSize];
  int sp = 0;
  stack[sp++] = 0;
  float tn, t;
  while (sp > 0) {
    const uint32_t idx = stack[--sp];
    const BvhNode n = load_node(nodes, idx);
    if (!intersect_aabb(n.bmin, n.bmax, r.origin, inv_d, tmin, tmax, tn)) continue;
    if (n.count > 0) {
      for (uint32_t i = n.left_or_first; i < n.left_or_first + n.count; ++i)
        if (intersect_triangle(load_triangle(s.triangles, i), r, tmin, tmax, t)) return true;
    } else {
      stack[sp++] = n.left_or_first;
      stack[sp++] = idx + 1;
    }
  }
  return false;
}

LUMEN_HDI bool closest_triangle(const SceneView& s, const Ray& r, float tmin, float& tmax, uint32_t& best) {
  return s.num_bvh_nodes > 0 ? closest_triangle_bvh(s, r, tmin, tmax, best)
                             : closest_triangle_brute(s, r, tmin, tmax, best);
}

LUMEN_HDI bool any_triangle(const SceneView& s, const Ray& r, float tmin, float tmax) {
  if (s.num_bvh_nodes > 0) return any_triangle_bvh(s, r, tmin, tmax);
  float t;
  for (uint32_t i = 0; i < s.num_triangles; ++i)
    if (intersect_triangle(s.triangles[i], r, tmin, tmax, t)) return true;
  return false;
}

// Fills the shading frame of a hit once its kind, index and t are known.
LUMEN_HDI void finalize_hit(const SceneView& s, const Ray& r, Hit& h) {
  h.p = r.at(h.t);
  Vec3 n_out;
  switch (h.kind) {
    case kPrimSphere: {
      const Sphere& sp = s.spheres[h.index];
      n_out = (h.p - sp.center) / sp.radius;
      h.material = sp.material;
      break;
    }
    case kPrimPlane:
      n_out = s.planes[h.index].normal;
      h.material = s.planes[h.index].material;
      break;
    case kPrimTriangle: {
      const Triangle& tri = s.triangles[h.index];
      n_out = normalize(cross(tri.e1, tri.e2));
      h.material = tri.material;
      break;
    }
    default:  // kPrimLight
      n_out = s.lights[h.index].normal;
      h.material = kInvalidIndex;
      break;
  }
  h.front_face = dot(r.dir, n_out) < 0.f;
  h.n = h.front_face ? n_out : -n_out;
}

// Closest hit over every primitive kind. Triangles go through the BVH when the
// view has one; spheres, planes and lights are few and tested directly.
LUMEN_HDI bool closest_hit(const SceneView& s, const Ray& r, float tmin, float tmax, Hit& h) {
  h.kind = kPrimNone;
  float t;
  for (uint32_t i = 0; i < s.num_spheres; ++i) {
    if (intersect_sphere(s.spheres[i], r, tmin, tmax, t)) {
      tmax = t;
      h.kind = kPrimSphere;
      h.index = i;
    }
  }
  for (uint32_t i = 0; i < s.num_planes; ++i) {
    if (intersect_plane(s.planes[i], r, tmin, tmax, t)) {
      tmax = t;
      h.kind = kPrimPlane;
      h.index = i;
    }
  }
  uint32_t tri = kInvalidIndex;
  if (s.num_triangles > 0 && closest_triangle(s, r, tmin, tmax, tri)) {
    h.kind = kPrimTriangle;
    h.index = tri;
  }
  for (uint32_t i = 0; i < s.num_lights; ++i) {
    if (intersect_quad(s.lights[i], r, tmin, tmax, t)) {
      tmax = t;
      h.kind = kPrimLight;
      h.index = i;
    }
  }
  if (h.kind == kPrimNone) return false;
  h.t = tmax;
  finalize_hit(s, r, h);
  return true;
}

// True if anything blocks the open segment (tmin, tmax) along the ray.
LUMEN_HDI bool occluded(const SceneView& s, const Ray& r, float tmin, float tmax) {
  float t;
  for (uint32_t i = 0; i < s.num_spheres; ++i)
    if (intersect_sphere(s.spheres[i], r, tmin, tmax, t)) return true;
  for (uint32_t i = 0; i < s.num_planes; ++i)
    if (intersect_plane(s.planes[i], r, tmin, tmax, t)) return true;
  if (s.num_triangles > 0 && any_triangle(s, r, tmin, tmax)) return true;
  for (uint32_t i = 0; i < s.num_lights; ++i)
    if (intersect_quad(s.lights[i], r, tmin, tmax, t)) return true;
  return false;
}

}  // namespace lumen
