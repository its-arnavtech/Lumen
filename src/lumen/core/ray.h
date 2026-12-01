#pragma once

#include "lumen/core/vec3.h"

namespace lumen {

struct Ray {
  Vec3 origin;
  Vec3 dir;  // unit length

  LUMEN_HDI Ray() {}
  LUMEN_HDI Ray(const Vec3& o, const Vec3& d) : origin(o), dir(d) {}
  LUMEN_HDI Vec3 at(float t) const { return origin + dir * t; }
};

// Moves a surface point off the surface, to the side the new ray leaves on,
// so the ray does not re-hit the surface it starts from.
LUMEN_HDI Vec3 offset_origin(const Vec3& p, const Vec3& n, const Vec3& dir) {
  return dot(dir, n) >= 0.f ? p + n * kRayEpsilon : p - n * kRayEpsilon;
}

}  // namespace lumen
