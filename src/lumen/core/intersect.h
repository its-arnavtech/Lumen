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

// Brute-force closest hit over the triangle array (the BVH path is added on top
// of this in the BVH module; this loop is also the E4 reference).
LUMEN_HDI bool closest_triangle_brute(const SceneView& s, const Ray& r, float tmin, float& tmax, uint32_t& best) {
  bool found = false;
  for (uint32_t i = 0; i < s.num_triangles; ++i) {
    float t;
    if (intersect_triangle(s.triangles[i], r, tmin, tmax, t)) {
      tmax = t;
      best = i;
      found = true;
    }
  }
  return found;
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

LUMEN_HDI bool closest_hit_brute(const SceneView& s, const Ray& r, float tmin, float tmax, Hit& h) {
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
  if (closest_triangle_brute(s, r, tmin, tmax, tri)) {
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
LUMEN_HDI bool occluded_brute(const SceneView& s, const Ray& r, float tmin, float tmax) {
  float t;
  for (uint32_t i = 0; i < s.num_spheres; ++i)
    if (intersect_sphere(s.spheres[i], r, tmin, tmax, t)) return true;
  for (uint32_t i = 0; i < s.num_planes; ++i)
    if (intersect_plane(s.planes[i], r, tmin, tmax, t)) return true;
  for (uint32_t i = 0; i < s.num_triangles; ++i)
    if (intersect_triangle(s.triangles[i], r, tmin, tmax, t)) return true;
  for (uint32_t i = 0; i < s.num_lights; ++i)
    if (intersect_quad(s.lights[i], r, tmin, tmax, t)) return true;
  return false;
}

// Entry points used by the integrator. The BVH module replaces the triangle
// loop with a tree traversal when a BVH is present.
LUMEN_HDI bool closest_hit(const SceneView& s, const Ray& r, float tmin, float tmax, Hit& h) {
  return closest_hit_brute(s, r, tmin, tmax, h);
}

LUMEN_HDI bool occluded(const SceneView& s, const Ray& r, float tmin, float tmax) {
  return occluded_brute(s, r, tmin, tmax);
}

}  // namespace lumen
