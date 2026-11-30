// Unidirectional path tracer with next-event estimation and MIS.
//
// One call traces one camera path through one pixel. The CPU and GPU back
// ends only differ in how they loop over pixels and samples; the estimator is
// this function on both (PDD D2), with counter-based random numbers (D4).
#pragma once

#include "lumen/core/bsdf.h"
#include "lumen/core/intersect.h"
#include "lumen/core/rng.h"

namespace lumen {

enum RenderFlags : uint32_t {
  kFlagNone = 0,
  kFlagNoNee = 1u << 0,  // BSDF sampling only (used to validate the MIS weights)
};

struct RenderSettings {
  uint32_t width = 256;
  uint32_t height = 256;
  uint32_t spp = 1;
  uint32_t seed = 0;           // selects an independent random stream
  uint32_t sample_offset = 0;  // index of the first sample (for multi-pass rendering)
  uint32_t max_depth = 8;      // maximum number of bounces
  uint32_t rr_depth = 3;       // Russian roulette from this bounce on
  float clamp = 0.f;           // > 0: clamp each sample's luminance (biased; off for references)
  uint32_t flags = kFlagNone;
};

// First-hit auxiliary buffers (PDD §5.3 data contract).
struct Aov {
  Vec3 albedo;  // reflectance; 1.0 for mirror, glass, emitters and the background
  Vec3 normal;  // camera space (x right, y up, z towards the viewer); 0 for the background
  float depth;  // distance along the view axis in scene units; 0 for the background
};

struct PathResult {
  Vec3 radiance;
  uint32_t rays;  // camera + bounce + shadow rays traced
};

// Per-vertex record of one path, for bisecting CPU/GPU differences (PoC E2).
constexpr int kMaxDebugVertices = 16;
struct PathVertex {
  uint32_t kind;     // PrimKind of the hit, kPrimNone for a miss
  uint32_t index;    // primitive index (authoring id for triangles)
  float t;           // hit distance
  Vec3 p, n;         // hit point and oriented normal
  Vec3 throughput;   // path throughput arriving at this vertex
  Vec3 radiance;     // radiance accumulated before this vertex
  uint32_t rng_dim;  // random dimensions consumed before this vertex
};
struct PathDebug {
  uint32_t count = 0;
  PathVertex v[kMaxDebugVertices];
};

LUMEN_HDI float power_heuristic(float a, float b) {
  const float a2 = a * a, b2 = b * b;
  return a2 + b2 > 0.f ? a2 / (a2 + b2) : 0.f;
}

LUMEN_HDI uint32_t pixel_index(const RenderSettings& s, uint32_t px, uint32_t py) { return py * s.width + px; }

// AOV values for a first hit (or the background when hit == nullptr).
LUMEN_HDI Aov make_aov(const SceneView& scene, const Hit* hit) {
  Aov a;
  if (!hit) {
    a.albedo = Vec3(1.f);
    a.normal = Vec3(0.f);
    a.depth = 0.f;
    return a;
  }
  if (hit->kind == kPrimLight) {
    a.albedo = Vec3(1.f);
  } else {
    const Material& m = scene.materials[hit->material];
    a.albedo = (m.type == kMatDiffuse || m.type == kMatGlossy) ? material_albedo(m, hit->p) : Vec3(1.f);
  }
  a.normal = scene.camera.to_camera_space(hit->n);
  a.depth = scene.camera.view_depth(hit->p);
  return a;
}

LUMEN_HDI Ray primary_ray(const SceneView& scene, const RenderSettings& s, uint32_t px, uint32_t py, Sampler& rng) {
  const float jx = rng.next(), jy = rng.next();
  float lu = 0.f, lv = 0.f;
  if (scene.camera.lens_radius > 0.f) {
    lu = rng.next();
    lv = rng.next();
  }
  return scene.camera.generate(static_cast<float>(px) + jx, static_cast<float>(py) + jy,
                               static_cast<int>(s.width), static_cast<int>(s.height), lu, lv);
}

// First-hit AOVs only (cheap); used for the dataset's shared AOV pass.
LUMEN_HDI Aov trace_aov(const SceneView& scene, const RenderSettings& s, uint32_t px, uint32_t py, uint32_t sample) {
  Sampler rng(pixel_index(s, px, py), sample, s.seed);
  const Ray ray = primary_ray(scene, s, px, py, rng);
  Hit hit;
  return closest_hit(scene, ray, 0.f, kInfinity, hit) ? make_aov(scene, &hit) : make_aov(scene, nullptr);
}

// Traces one path. If aov != nullptr it receives the first-hit AOVs.
LUMEN_HDI PathResult trace_path(const SceneView& scene, const RenderSettings& s, uint32_t px, uint32_t py,
                                uint32_t sample, Aov* aov, PathDebug* debug = nullptr) {
  Sampler rng(pixel_index(s, px, py), sample, s.seed);
  Ray ray = primary_ray(scene, s, px, py, rng);

  const bool use_nee = (s.flags & kFlagNoNee) == 0 && scene.num_lights > 0;
  const float light_select_pdf = scene.num_lights > 0 ? 1.f / static_cast<float>(scene.num_lights) : 0.f;

  Vec3 L(0.f);
  Vec3 throughput(1.f);
  uint32_t rays = 0;
  bool prev_delta = true;  // camera rays count as "specular": emitters seen directly get full weight
  float prev_pdf = 0.f;    // solid-angle pdf of the BSDF sample that produced `ray`

  for (uint32_t depth = 0;; ++depth) {
    Hit hit;
    ++rays;
    const bool found = closest_hit(scene, ray, 0.f, kInfinity, hit);
    if (debug && debug->count < static_cast<uint32_t>(kMaxDebugVertices)) {
      PathVertex& v = debug->v[debug->count++];
      v.kind = found ? hit.kind : static_cast<uint32_t>(kPrimNone);
      v.index = !found ? kInvalidIndex : (hit.kind == kPrimTriangle ? triangle_id(scene, hit.index) : hit.index);
      v.t = found ? hit.t : kInfinity;
      v.p = found ? hit.p : Vec3(0.f);
      v.n = found ? hit.n : Vec3(0.f);
      v.throughput = throughput;
      v.radiance = L;
      v.rng_dim = rng.dim;
    }
    if (!found) {
      if (depth == 0 && aov) *aov = make_aov(scene, nullptr);
      L += throughput * scene.environment;
      break;
    }
    if (depth == 0 && aov) *aov = make_aov(scene, &hit);
    const Vec3 wo = -ray.dir;

    // --- emission -----------------------------------------------------------
    if (hit.kind == kPrimLight) {
      const QuadLight& light = scene.lights[hit.index];
      if (hit.front_face) {
        float w = 1.f;
        if (use_nee && !prev_delta) {
          const float cos_l = dot(wo, light.normal);
          const float light_pdf = light_select_pdf * hit.t * hit.t / (cos_l * light.area);
          w = power_heuristic(prev_pdf, light_pdf);
        }
        L += throughput * light.emission * w;
      }
      break;  // lights are opaque, non-reflective emitters
    }
    const Material& mat = scene.materials[hit.material];
    if (!is_black(mat.emission)) L += throughput * mat.emission;  // not NEE-sampled: full weight
    if (mat.type == kMatEmissive) break;

    if (depth >= s.max_depth) break;

    const Vec3 albedo = material_albedo(mat, hit.p);

    // --- next-event estimation on the quad lights ---------------------------
    if (use_nee && !is_delta_material(mat.type)) {
      const float ul = rng.next(), u1 = rng.next(), u2 = rng.next();
      uint32_t li = static_cast<uint32_t>(ul * static_cast<float>(scene.num_lights));
      if (li >= scene.num_lights) li = scene.num_lights - 1;
      const QuadLight& light = scene.lights[li];
      const Vec3 lp = light.corner + light.edge_u * u1 + light.edge_v * u2;
      Vec3 to_light = lp - hit.p;
      const float dist2 = dot(to_light, to_light);
      const float dist = sqrtf(dist2);
      to_light = to_light / dist;
      const float cos_l = -dot(to_light, light.normal);
      const float cos_s = dot(to_light, hit.n);
      if (cos_l > 0.f && cos_s > 0.f) {
        const Vec3 f = bsdf_eval(mat, albedo, wo, to_light, hit.n);
        if (!is_black(f)) {
          ++rays;
          // Aim the shadow ray from the offset origin at the light sample itself,
          // so the light is exactly at t = shadow_dist and never self-occludes.
          const Vec3 so = offset_origin(hit.p, hit.n, to_light);
          Vec3 sd = lp - so;
          const float shadow_dist = length(sd);
          sd = sd / shadow_dist;
          if (!occluded(scene, Ray(so, sd), 0.f, shadow_dist * (1.f - 1e-4f))) {
            const float light_pdf = light_select_pdf * dist2 / (cos_l * light.area);
            const float w = power_heuristic(light_pdf, bsdf_pdf(mat, wo, to_light, hit.n));
            L += throughput * f * light.emission * (cos_s * w / light_pdf);
          }
        }
      }
    }

    // --- continue the path ----------------------------------------------------
    BsdfSample bs;
    const float b1 = rng.next(), b2 = rng.next(), b3 = rng.next();
    if (!bsdf_sample(mat, albedo, wo, hit.n, hit.front_face, b1, b2, b3, bs)) break;
    throughput *= bs.weight;
    prev_delta = bs.delta;
    prev_pdf = bs.pdf;
    if (is_black(throughput)) break;

    if (depth + 1 >= s.rr_depth) {
      const float q = fminf(max_component(throughput), 0.95f);
      if (rng.next() >= q) break;
      throughput /= q;
    }
    ray = Ray(offset_origin(hit.p, hit.n, bs.wi), bs.wi);
  }

  if (!is_finite(L)) L = Vec3(0.f);  // never let a NaN poison an accumulation buffer
  if (s.clamp > 0.f) {
    const float lum = luminance(L);
    if (lum > s.clamp) L *= s.clamp / lum;
  }
  PathResult r;
  r.radiance = L;
  r.rays = rays;
  return r;
}

}  // namespace lumen
