// BSDFs: Lambertian, perfect mirror, smooth dielectric (glass), GGX glossy.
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

// --- GGX microfacet reflection (FR-18) ----------------------------------------
// Trowbridge-Reitz distribution, height-correlated Smith masking-shadowing,
// Schlick Fresnel with F0 = albedo. Directions are sampled from the
// distribution of visible normals (Heitz 2018), so the sample weight is
// F * G2 / G1(wo) and never exceeds 1 for F0 <= 1.

// alpha is floored at 0.02 (roughness ~0.14): narrower lobes are below float precision when
// the half vector is recomputed (pdf errors > 10% at alpha 0.0025). Use the mirror material
// for perfect reflection.
LUMEN_HDI float ggx_alpha(const Material& m) { return fmaxf(m.roughness * m.roughness, 0.02f); }

LUMEN_HDI float ggx_d(float alpha, float cos_h) {
  const float a2 = alpha * alpha;
  const float d = cos_h * cos_h * (a2 - 1.f) + 1.f;
  return a2 / (kPi * d * d);
}

LUMEN_HDI float ggx_lambda(float alpha, float cos_t) {
  const float c2 = cos_t * cos_t;
  const float tan2 = fmaxf(0.f, 1.f - c2) / fmaxf(c2, 1e-12f);
  return 0.5f * (sqrtf(1.f + alpha * alpha * tan2) - 1.f);
}

LUMEN_HDI float ggx_g1(float alpha, float cos_t) { return 1.f / (1.f + ggx_lambda(alpha, cos_t)); }

LUMEN_HDI float ggx_g2(float alpha, float cos_o, float cos_i) {
  return 1.f / (1.f + ggx_lambda(alpha, cos_o) + ggx_lambda(alpha, cos_i));
}

LUMEN_HDI Vec3 fresnel_schlick(const Vec3& f0, float cos_t) {
  const float m = fminf(fmaxf(1.f - cos_t, 0.f), 1.f);
  const float m5 = m * m * m * m * m;
  return f0 + (Vec3(1.f) - f0) * m5;
}

// Visible-normal sample in the local frame (normal = +z), wo.z > 0.
LUMEN_HDI Vec3 ggx_sample_vndf(const Vec3& wo, float alpha, float u1, float u2) {
  const Vec3 vh = normalize(Vec3(alpha * wo.x, alpha * wo.y, wo.z));
  const float lensq = vh.x * vh.x + vh.y * vh.y;
  const Vec3 t1 = lensq > 0.f ? Vec3(-vh.y, vh.x, 0.f) * (1.f / sqrtf(lensq)) : Vec3(1.f, 0.f, 0.f);
  const Vec3 t2 = cross(vh, t1);
  const float r = sqrtf(u1);
  const float phi = kTwoPi * u2;
  const float p1 = r * cosf(phi);
  float p2 = r * sinf(phi);
  const float s = 0.5f * (1.f + vh.z);
  p2 = (1.f - s) * sqrtf(fmaxf(0.f, 1.f - p1 * p1)) + s * p2;
  const Vec3 nh = t1 * p1 + t2 * p2 + vh * sqrtf(fmaxf(0.f, 1.f - p1 * p1 - p2 * p2));
  return normalize(Vec3(alpha * nh.x, alpha * nh.y, fmaxf(1e-6f, nh.z)));
}

// f(wo, wi) for non-delta materials (0 for delta materials).
LUMEN_HDI Vec3 bsdf_eval(const Material& m, const Vec3& albedo, const Vec3& wo, const Vec3& wi, const Vec3& n) {
  if (m.type == kMatDiffuse) return dot(wi, n) > 0.f ? albedo * kInvPi : Vec3(0.f);
  if (m.type == kMatGlossy) {
    const float cos_o = dot(wo, n), cos_i = dot(wi, n);
    if (cos_o <= 0.f || cos_i <= 0.f) return Vec3(0.f);
    const Vec3 h = normalize(wo + wi);
    const float alpha = ggx_alpha(m);
    const float d = ggx_d(alpha, dot(h, n));
    const float g = ggx_g2(alpha, cos_o, cos_i);
    return fresnel_schlick(albedo, dot(wo, h)) * (d * g / (4.f * cos_o * cos_i));
  }
  return Vec3(0.f);
}

// Solid-angle pdf of bsdf_sample producing wi (0 for delta materials).
LUMEN_HDI float bsdf_pdf(const Material& m, const Vec3& wo, const Vec3& wi, const Vec3& n) {
  if (m.type == kMatDiffuse) return fmaxf(0.f, dot(wi, n)) * kInvPi;
  if (m.type == kMatGlossy) {
    const float cos_o = dot(wo, n), cos_i = dot(wi, n);
    if (cos_o <= 0.f || cos_i <= 0.f) return 0.f;
    const Vec3 h = normalize(wo + wi);
    const float alpha = ggx_alpha(m);
    // Visible-normal pdf D_wo(h) = G1(wo) max(0, wo.h) D(h) / cos_o, times the reflection Jacobian 1 / (4 wo.h).
    return ggx_g1(alpha, cos_o) * ggx_d(alpha, dot(h, n)) / (4.f * cos_o);
  }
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
    case kMatGlossy: {
      const Onb frame(n);
      const Vec3 wo_l = frame.to_local(wo);
      if (wo_l.z <= 0.f) return false;
      const float alpha = ggx_alpha(m);
      const Vec3 h_l = ggx_sample_vndf(wo_l, alpha, u1, u2);
      const Vec3 wi_l = reflect(-wo_l, h_l);
      if (wi_l.z <= 0.f) return false;  // reflected below the surface: energy lost (single scattering)
      s.wi = frame.to_world(wi_l);
      const float g1 = ggx_g1(alpha, wo_l.z);
      s.weight = fresnel_schlick(albedo, dot(wo_l, h_l)) * (ggx_g2(alpha, wo_l.z, wi_l.z) / g1);
      s.pdf = g1 * ggx_d(alpha, h_l.z) / (4.f * wo_l.z);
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
