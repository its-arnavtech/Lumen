// Shared core II: BSDFs, integrator and host reference renderer (#3).
#include <cmath>
#include <vector>

#include "lumen/core/integrator.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;

namespace {

double mean_of(const std::vector<float>& v) {
  double s = 0;
  for (float x : v) s += x;
  return s / static_cast<double>(v.size());
}

double rmse(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
  return std::sqrt(s / static_cast<double>(a.size()));
}

RenderSettings settings(uint32_t w, uint32_t h, uint32_t spp) {
  RenderSettings s;
  s.width = w;
  s.height = h;
  s.spp = spp;
  return s;
}

// Pixel that the camera maps a world point to.
void project(const Camera& c, const Vec3& p, int w, int h, int& px, int& py) {
  const Vec3 d = p - c.position;
  const float z = dot(d, c.forward);
  const float sx = dot(d, c.right) / z / (c.tan_half_fov * float(w) / float(h));
  const float sy = dot(d, c.up) / z / c.tan_half_fov;
  px = static_cast<int>((sx + 1.f) * 0.5f * w);
  py = static_cast<int>((1.f - sy) * 0.5f * h);
}

}  // namespace

TEST(bsdf, diffuse_eval_and_pdf_are_consistent) {
  const Material m = make_diffuse(Vec3(0.6f, 0.3f, 0.9f));
  const Vec3 n = normalize(Vec3(0.2f, 1.f, -0.4f));
  const Vec3 wo = normalize(Vec3(0.5f, 1.f, 0.1f));
  // Uniform sphere sampling: E[f cos / p_uniform] = albedo, E[pdf / p_uniform] = 1.
  const int N = 400000;
  Vec3 reflect_sum(0.f);
  double pdf_sum = 0;
  for (int i = 0; i < N; ++i) {
    const float u1 = rand01(i, 0, 0), u2 = rand01(i, 0, 1);
    const float z = 1.f - 2.f * u1, r = std::sqrt(std::fmax(0.f, 1.f - z * z)), phi = kTwoPi * u2;
    const Vec3 wi(r * std::cos(phi), r * std::sin(phi), z);
    const float p_uniform = 1.f / (4.f * kPi);
    reflect_sum += bsdf_eval(m, m.albedo, wo, wi, n) * (std::fmax(0.f, dot(wi, n)) / p_uniform);
    pdf_sum += bsdf_pdf(m, wo, wi, n) / p_uniform;
  }
  CHECK_NEAR(reflect_sum.x / N, 0.6, 0.01);
  CHECK_NEAR(reflect_sum.y / N, 0.3, 0.005);
  CHECK_NEAR(reflect_sum.z / N, 0.9, 0.015);
  CHECK_NEAR(pdf_sum / N, 1.0, 0.01);
}

TEST(bsdf, diffuse_sampling_matches_pdf_and_conserves_energy) {
  const Material m = make_diffuse(Vec3(1.f));
  const Vec3 n(0, 0, 1), wo = normalize(Vec3(0.3f, 0.f, 1.f));
  double cos_sum = 0;
  const int N = 200000;
  for (int i = 0; i < N; ++i) {
    BsdfSample s;
    CHECK(bsdf_sample(m, m.albedo, wo, n, true, rand01(i, 1, 0), rand01(i, 1, 1), 0.5f, s));
    CHECK(!s.delta);
    CHECK(s.weight.x <= 1.f + 1e-6f);  // albedo 1: weight exactly 1, never gains energy
    CHECK_NEAR(s.pdf, bsdf_pdf(m, wo, s.wi, n), 1e-5);
    cos_sum += dot(s.wi, n);
  }
  CHECK_NEAR(cos_sum / N, 2.0 / 3.0, 0.005);  // E[cos] under a cosine-weighted pdf
}

TEST(bsdf, mirror_reflects) {
  const Material m = make_mirror(Vec3(0.9f));
  const Vec3 n(0, 1, 0), wo = normalize(Vec3(1, 1, 0));
  BsdfSample s;
  CHECK(bsdf_sample(m, m.albedo, wo, n, true, 0.3f, 0.7f, 0.1f, s));
  CHECK(s.delta);
  CHECK_NEAR(s.wi.x, -wo.x, 1e-6);
  CHECK_NEAR(s.wi.y, wo.y, 1e-6);
  CHECK_NEAR(s.weight.x, 0.9, 1e-6);
  CHECK_NEAR(bsdf_pdf(m, wo, s.wi, n), 0.0, 0);
}

TEST(bsdf, glass_fresnel_and_snell) {
  float cos_t;
  CHECK_NEAR(fresnel_dielectric(1.f, 1.f / 1.5f, cos_t), 0.04, 1e-6);  // ((1 - 1.5) / (1 + 1.5))^2
  CHECK_NEAR(cos_t, 1.0, 1e-6);
  CHECK(fresnel_dielectric(1e-4f, 1.f / 1.5f, cos_t) > 0.99f);         // grazing incidence
  // From inside: beyond the critical angle (sin > 1/1.5) is total internal reflection.
  const float crit_cos = std::sqrt(1.f - 1.f / (1.5f * 1.5f));
  CHECK_NEAR(fresnel_dielectric(crit_cos * 0.99f, 1.5f, cos_t), 1.0, 0);
  CHECK(fresnel_dielectric(crit_cos * 1.01f, 1.5f, cos_t) < 1.f);

  // Refracted direction obeys Snell's law: sin_t = sin_i / ior when entering.
  const Material glass = make_glass(1.5f);
  const Vec3 n(0, 1, 0), wo = normalize(Vec3(0.5f, 1.f, 0.f));
  BsdfSample s;
  CHECK(bsdf_sample(glass, glass.albedo, wo, n, true, 0.f, 0.f, 0.999f, s));  // u3 > F: refract
  CHECK(s.delta && s.wi.y < 0.f);
  const float sin_i = std::sqrt(1.f - wo.y * wo.y), sin_t = std::sqrt(1.f - s.wi.y * s.wi.y);
  CHECK_NEAR(sin_t, sin_i / 1.5f, 1e-5);
  CHECK_NEAR(s.weight.x, 1.f / (1.5f * 1.5f), 1e-5);  // radiance compression on entry
  CHECK(bsdf_sample(glass, glass.albedo, wo, n, true, 0.f, 0.f, 0.0f, s));    // u3 < F: reflect
  CHECK(s.wi.y > 0.f);
}

TEST(integrator, white_furnace_s0) {
  const Scene scene = make_s0_furnace();
  Framebuffer fb;
  render_host(scene.view(), settings(64, 64, 16), fb);
  const double m = mean_of(fb.beauty);
  CHECK_MSG(std::fabs(m - 1.0) < 1e-3, "furnace mean " + std::to_string(m));
  float lo = 1e9f, hi = -1e9f;
  for (float v : fb.beauty) { lo = std::fmin(lo, v); hi = std::fmax(hi, v); }
  CHECK_NEAR(lo, 1.0, 1e-4);  // a convex sphere re-emits exactly what it receives
  CHECK_NEAR(hi, 1.0, 1e-4);
}

TEST(integrator, interior_furnace_multibounce) {
  // Camera inside a closed sphere with albedo a and emission e: L = e / (1 - a).
  SceneBuilder b("interior_furnace");
  Material m = make_diffuse(Vec3(0.8f));
  m.emission = Vec3(0.2f);
  b.add_sphere(Vec3(0.f), 1.f, b.add_material(m));
  b.set_camera(Camera::look_at(Vec3(0.f), Vec3(0, 0, -1), Vec3(0, 1, 0), 60.f));
  const Scene scene = b.build();
  RenderSettings s = settings(64, 64, 32);
  s.max_depth = 400;
  Framebuffer fb;
  render_host(scene.view(), s, fb);
  const double mean = mean_of(fb.beauty);
  CHECK_MSG(std::fabs(mean - 1.0) < 0.01, "interior furnace mean " + std::to_string(mean));
}

TEST(integrator, mis_matches_bsdf_sampling_only) {
  const Scene scene = make_s1_cornell();
  RenderSettings s = settings(32, 32, 512);
  Framebuffer with_nee, without_nee;
  render_host(scene.view(), s, with_nee);
  s.flags = kFlagNoNee;
  s.seed = 1;
  render_host(scene.view(), s, without_nee);
  const double a = mean_of(with_nee.beauty), b = mean_of(without_nee.beauty);
  CHECK_MSG(std::fabs(a - b) / a < 0.015, "NEE mean " + std::to_string(a) + " vs BSDF-only " + std::to_string(b));
}

TEST(integrator, deterministic_per_seed) {
  const Scene scene = make_s2_mirror_glass();
  RenderSettings s = settings(32, 32, 4);
  Framebuffer a, b, c;
  render_host(scene.view(), s, a);
  render_host(scene.view(), s, b);
  s.seed = 7;
  render_host(scene.view(), s, c);
  CHECK(a.beauty == b.beauty);
  CHECK(a.normal == b.normal);
  CHECK(a.beauty != c.beauty);
}

TEST(integrator, error_falls_as_inverse_sqrt_spp) {
  const Scene scene = make_s1_cornell();
  Framebuffer ref;
  RenderSettings s = settings(24, 24, 2048);
  s.seed = 1000;
  render_host(scene.view(), s, ref);
  const uint32_t spps[] = {8, 32, 128};
  double logs[3], loge[3];
  for (int i = 0; i < 3; ++i) {
    Framebuffer fb;
    s.spp = spps[i];
    s.seed = i;
    render_host(scene.view(), s, fb);
    logs[i] = std::log(double(spps[i]));
    loge[i] = std::log(rmse(fb.beauty, ref.beauty));
  }
  const double mx = (logs[0] + logs[1] + logs[2]) / 3, my = (loge[0] + loge[1] + loge[2]) / 3;
  double num = 0, den = 0;
  for (int i = 0; i < 3; ++i) { num += (logs[i] - mx) * (loge[i] - my); den += (logs[i] - mx) * (logs[i] - mx); }
  const double slope = num / den;
  CHECK_MSG(slope > -0.65 && slope < -0.35, "log RMSE vs log spp slope " + std::to_string(slope));
}

TEST(integrator, finite_and_non_negative) {
  for (const char* name : {"s2_mirror_glass", "s4_unseen", "s1_cornell"}) {
    const Scene scene = make_builtin_scene(name);
    Framebuffer fb;
    const RenderStats st = render_host(scene.view(), settings(48, 48, 8), fb);
    bool ok = true;
    for (float v : fb.beauty) ok = ok && std::isfinite(v) && v >= 0.f;
    CHECK_MSG(ok, name);
    CHECK(st.rays >= 48u * 48u * 8u);  // at least one camera ray per sample
  }
}

TEST(integrator, aov_conventions) {
  const Scene s0 = make_s0_furnace();
  Framebuffer fb;
  render_host(s0.view(), settings(65, 65, 4), fb);
  const size_t c = 32 * 65 + 32;  // centre pixel looks at the sphere's nearest point
  CHECK_NEAR(fb.normal[3 * c + 2], 1.0, 1e-3);
  CHECK_NEAR(fb.depth[c], 3.0, 1e-2);  // camera at z = 4, sphere surface at z = 1
  CHECK_NEAR(fb.albedo[3 * c], 1.0, 1e-6);
  CHECK_NEAR(fb.depth[0], 0.0, 0);      // corner sees the background
  CHECK_NEAR(fb.normal[0], 0.0, 0);
  CHECK_NEAR(fb.albedo[0], 1.0, 0);

  // Mirror and glass report albedo 1 (data contract).
  const Scene s2 = make_s2_mirror_glass();
  Framebuffer fb2;
  render_host(s2.view(), settings(64, 64, 1), fb2);
  for (int k = 0; k < 2; ++k) {
    int px, py;
    project(s2.camera, s2.spheres[k].center, 64, 64, px, py);
    const size_t i = static_cast<size_t>(py) * 64 + px;
    CHECK_NEAR(fb2.albedo[3 * i + 0], 1.0, 1e-6);
    CHECK_NEAR(fb2.albedo[3 * i + 2], 1.0, 1e-6);
  }
}

TEST(integrator, aov_pass_matches_beauty_pass) {
  const Scene scene = make_s4_unseen();
  Framebuffer beauty, aov;
  render_host(scene.view(), settings(40, 30, 3), beauty);
  render_aov_host(scene.view(), settings(40, 30, 3), aov);
  CHECK(beauty.albedo == aov.albedo);
  CHECK(beauty.normal == aov.normal);
  CHECK(beauty.depth == aov.depth);
}
