// Pinhole camera with an optional thin lens (lens_radius > 0 enables depth of
// field). Image coordinates: x to the right, y down, pixel (0, 0) top-left.
#pragma once

#include "lumen/core/ray.h"

namespace lumen {

struct Camera {
  Vec3 position{0.f, 0.f, 0.f};
  Vec3 forward{0.f, 0.f, -1.f};  // unit view direction
  Vec3 right{1.f, 0.f, 0.f};     // unit, image +x
  Vec3 up{0.f, 1.f, 0.f};        // unit, image -y
  float tan_half_fov = 0.36397f; // tan(vertical fov / 2), default 40 degrees
  float lens_radius = 0.f;       // 0 = pinhole
  float focus_distance = 1.f;    // distance to the plane in focus (thin lens only)

  static Camera look_at(const Vec3& pos, const Vec3& target, const Vec3& up_hint, float vfov_degrees) {
    Camera c;
    c.position = pos;
    c.forward = normalize(target - pos);
    c.right = normalize(cross(c.forward, up_hint));
    c.up = cross(c.right, c.forward);
    c.tan_half_fov = tanf(0.5f * vfov_degrees * kPi / 180.f);
    c.focus_distance = length(target - pos);
    return c;
  }

  // Primary ray through continuous pixel coordinates (px, py) in [0, w) x [0, h).
  // (lens_u, lens_v) in [0, 1)^2 pick a point on the lens when lens_radius > 0.
  LUMEN_HDI Ray generate(float px, float py, int width, int height, float lens_u = 0.f, float lens_v = 0.f) const {
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float sx = (2.f * px / static_cast<float>(width) - 1.f) * tan_half_fov * aspect;
    const float sy = (1.f - 2.f * py / static_cast<float>(height)) * tan_half_fov;
    const Vec3 dir = normalize(forward + right * sx + up * sy);
    if (lens_radius <= 0.f) return Ray(position, dir);
    // Thin lens: aim every lens sample at the same point on the focal plane.
    const float ft = focus_distance / dot(dir, forward);
    const Vec3 focus_point = position + dir * ft;
    const float r = lens_radius * sqrtf(lens_u);
    const float phi = kTwoPi * lens_v;
    const Vec3 origin = position + right * (r * cosf(phi)) + up * (r * sinf(phi));
    return Ray(origin, normalize(focus_point - origin));
  }

  // World direction to camera space: x right, y up, z towards the viewer
  // (the camera looks down -z). Used for the normal AOV.
  LUMEN_HDI Vec3 to_camera_space(const Vec3& d) const { return Vec3(dot(d, right), dot(d, up), -dot(d, forward)); }

  // Linear depth of a world point: distance along the view axis, scene units.
  LUMEN_HDI float view_depth(const Vec3& p) const { return dot(p - position, forward); }
};

}  // namespace lumen
