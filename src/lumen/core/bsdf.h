// BSDFs: Lambertian, perfect mirror, smooth dielectric (glass).
//
// Conventions: wo points away from the surface towards the previous vertex,
// n is the unit geometric normal flipped to the side of wo (dot(wo, n) > 0).
// "weight" is f * |cos(wi)| / pdf, the factor the path throughput is
// multiplied by. Delta lobes (mirror, glass) have no evaluable pdf.
#pragma once

#include "lumen/core/scene_types.h"

namespace lumen {

struct BsdfSample {
  Vec3 wi;
  Vec3 weight;
  float pdf = 0.f;     // solid-angle pdf (0 for delta lobes)
  bool delta = false;
};

// Cosine-weighted direction around n.
LUMEN_HDI Vec3 sample_cosine_hemisphere(const Vec3& n, float u1, float u2) {
  const float r = sqrtf(u1);
  const float phi = kTwoPi * u2;
  const Vec3 local(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(0.f, 1.f - u1)));
  return Onb(n).to_world(local);
}

// Unpolarized Fresnel reflectance of a smooth dielectric interface.
// cos_i > 0 is measured on the side of the incident direction; eta = eta_i / eta_t.
LUMEN_HDI float fresnel_dielectric(float cos_i, float eta, float& cos_t) {
  const float sin2_t = eta * eta * fmaxf(0.f, 1.f - cos_i * cos_i);
  if (sin2_t >= 1.f) {
    cos_t = 0.f;
    return 1.f;  // total internal reflection
  }
  cos_t = sqrtf(1.f - sin2_t);
  const float k = 1.f / eta;  // eta_t / eta_i
  const float r_par = (k * cos_i - cos_t) / (k * cos_i + cos_t);
  const float r_perp = (cos_i - k * cos_t) / (cos_i + k * cos_t);
  return 0.5f * (r_par * r_par + r_perp * r_perp);
}

// f(wo, wi) for non-delta materials (0 for delta materials).
LUMEN_HDI Vec3 bsdf_eval(const Material& m, const Vec3& albedo, const Vec3& wo, const Vec3& wi, const Vec3& n) {
  (void)wo;
  if (m.type == kMatDiffuse) return dot(wi, n) > 0.f ? albedo * kInvPi : Vec3(0.f);
  return Vec3(0.f);
}

// Solid-angle pdf of bsdf_sample producing wi (0 for delta materials).
LUMEN_HDI float bsdf_pdf(const Material& m, const Vec3& wo, const Vec3& wi, const Vec3& n) {
  (void)wo;
  if (m.type == kMatDiffuse) return fmaxf(0.f, dot(wi, n)) * kInvPi;
  return 0.f;
}

// Samples an incident direction. front_face tells glass whether the ray
// arrived from outside (entering) or inside (exiting). Returns false if the
// path should terminate (absorbing material, sample below the surface).
LUMEN_HDI bool bsdf_sample(const Material& m, const Vec3& albedo, const Vec3& wo, const Vec3& n, bool front_face,
                           float u1, float u2, float u3, BsdfSample& s) {
  switch (m.type) {
    case kMatDiffuse: {
      s.wi = sample_cosine_hemisphere(n, u1, u2);
      const float cos_i = dot(s.wi, n);
      if (cos_i <= 0.f) return false;
      s.pdf = cos_i * kInvPi;
      s.weight = albedo;  // (albedo / pi) * cos / (cos / pi)
      s.delta = false;
      return true;
    }
    case kMatMirror: {
      s.wi = reflect(-wo, n);
      s.weight = albedo;
      s.pdf = 0.f;
      s.delta = true;
      return true;
    }
    case kMatGlass: {
      const float eta = front_face ? 1.f / m.ior : m.ior;  // eta_i / eta_t, i = side of wo
      const float cos_i = fminf(dot(wo, n), 1.f);
      float cos_t;
      const float F = fresnel_dielectric(cos_i, eta, cos_t);
      s.pdf = 0.f;
      s.delta = true;
      if (u3 < F) {
        s.wi = reflect(-wo, n);
        s.weight = albedo;  // (F / cos) * cos / F
      } else {
        s.wi = normalize(-wo * eta + n * (eta * cos_i - cos_t));
        // Radiance is compressed by (eta_i / eta_t)^2 when it crosses into the
        // camera-side medium; closed objects cancel out on entry and exit.
        s.weight = albedo * (eta * eta);
      }
      return true;
    }
    default:
      return false;  // emissive: absorbs
  }
}

}  // namespace lumen
