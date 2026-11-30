// Small 3-component float vector used for points, directions and RGB colour.
#pragma once

#include <cmath>

#include "lumen/core/hd.h"

namespace lumen {

// min/max without NaN handling. MSVC compiles fminf/fmaxf to library calls;
// these become single minss/maxss instructions on the host and min/max on the GPU.
LUMEN_HDI float min_f(float a, float b) {
#if defined(__CUDA_ARCH__)
  return fminf(a, b);
#else
  return a < b ? a : b;
#endif
}
LUMEN_HDI float max_f(float a, float b) {
#if defined(__CUDA_ARCH__)
  return fmaxf(a, b);
#else
  return a > b ? a : b;
#endif
}

struct Vec3 {
  float x, y, z;

  LUMEN_HDI Vec3() : x(0.f), y(0.f), z(0.f) {}
  LUMEN_HDI explicit Vec3(float s) : x(s), y(s), z(s) {}
  LUMEN_HDI Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

  LUMEN_HDI float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
  LUMEN_HDI float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

  LUMEN_HDI Vec3 operator-() const { return Vec3(-x, -y, -z); }
  LUMEN_HDI Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
  LUMEN_HDI Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
  LUMEN_HDI Vec3& operator*=(const Vec3& o) { x *= o.x; y *= o.y; z *= o.z; return *this; }
  LUMEN_HDI Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
  LUMEN_HDI Vec3& operator/=(float s) { const float inv = 1.f / s; x *= inv; y *= inv; z *= inv; return *this; }
};

LUMEN_HDI Vec3 operator+(const Vec3& a, const Vec3& b) { return Vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
LUMEN_HDI Vec3 operator-(const Vec3& a, const Vec3& b) { return Vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
LUMEN_HDI Vec3 operator*(const Vec3& a, const Vec3& b) { return Vec3(a.x * b.x, a.y * b.y, a.z * b.z); }
LUMEN_HDI Vec3 operator/(const Vec3& a, const Vec3& b) { return Vec3(a.x / b.x, a.y / b.y, a.z / b.z); }
LUMEN_HDI Vec3 operator*(const Vec3& a, float s) { return Vec3(a.x * s, a.y * s, a.z * s); }
LUMEN_HDI Vec3 operator*(float s, const Vec3& a) { return Vec3(a.x * s, a.y * s, a.z * s); }
LUMEN_HDI Vec3 operator/(const Vec3& a, float s) { const float inv = 1.f / s; return Vec3(a.x * inv, a.y * inv, a.z * inv); }

LUMEN_HDI float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
LUMEN_HDI Vec3 cross(const Vec3& a, const Vec3& b) {
  return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
LUMEN_HDI float length_squared(const Vec3& a) { return dot(a, a); }
LUMEN_HDI float length(const Vec3& a) { return sqrtf(dot(a, a)); }
LUMEN_HDI Vec3 normalize(const Vec3& a) { return a * (1.f / sqrtf(dot(a, a))); }

LUMEN_HDI Vec3 vmin(const Vec3& a, const Vec3& b) { return Vec3(min_f(a.x, b.x), min_f(a.y, b.y), min_f(a.z, b.z)); }
LUMEN_HDI Vec3 vmax(const Vec3& a, const Vec3& b) { return Vec3(max_f(a.x, b.x), max_f(a.y, b.y), max_f(a.z, b.z)); }
LUMEN_HDI float max_component(const Vec3& a) { return max_f(a.x, max_f(a.y, a.z)); }
LUMEN_HDI float min_component(const Vec3& a) { return min_f(a.x, min_f(a.y, a.z)); }
LUMEN_HDI float luminance(const Vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }
LUMEN_HDI bool is_black(const Vec3& c) { return c.x <= 0.f && c.y <= 0.f && c.z <= 0.f; }
LUMEN_HDI bool finite(float v) {
#if defined(__CUDACC__)
  return isfinite(v);
#else
  return std::isfinite(v);
#endif
}
LUMEN_HDI bool is_finite(const Vec3& c) { return finite(c.x) && finite(c.y) && finite(c.z); }

LUMEN_HDI Vec3 reflect(const Vec3& v, const Vec3& n) { return v - n * (2.f * dot(v, n)); }

// Orthonormal basis around a unit normal (Duff et al. 2017, branchless).
struct Onb {
  Vec3 t, b, n;
  LUMEN_HDI explicit Onb(const Vec3& normal) : n(normal) {
    const float sign = copysignf(1.f, n.z);
    const float a = -1.f / (sign + n.z);
    const float bb = n.x * n.y * a;
    t = Vec3(1.f + sign * n.x * n.x * a, sign * bb, -sign * n.x);
    b = Vec3(bb, sign + n.y * n.y * a, -n.y);
  }
  LUMEN_HDI Vec3 to_world(const Vec3& v) const { return t * v.x + b * v.y + n * v.z; }
  LUMEN_HDI Vec3 to_local(const Vec3& v) const { return Vec3(dot(v, t), dot(v, b), dot(v, n)); }
};

}  // namespace lumen
