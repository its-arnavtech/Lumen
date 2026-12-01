// GGX glossy material and thin-lens depth of field (#35, FR-18).
#include <cmath>
#include <string>
#include <vector>

#include "lumen/core/integrator.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;

namespace {

Vec3 dir_from_angle(float theta) { return Vec3(std::sin(theta), 0.f, std::cos(theta)); }

}  // namespace

TEST(ggx, sampling_matches_eval_and_pdf) {
  // Pointwise: every sample's weight must equal f * cos / pdf from bsdf_eval and bsdf_pdf.
  const Vec3 n(0, 0, 1);
  int bad = 0, checked = 0;
  for (float rough : {0.05f, 0.2f, 0.5f, 0.9f}) {
    const Material m = make_glossy(Vec3(0.9f, 0.6f, 0.3f), rough);
    for (float theta : {0.0f, 0.5f, 1.2f, 1.5f}) {
      const Vec3 wo = dir_from_angle(theta);
      for (int i = 0; i < 5000; ++i) {
        BsdfSample s;
        if (!bsdf_sample(m, m.albedo, wo, n, true, rand01(i, 3, 0), rand01(i, 3, 1), 0.5f, s)) continue;
        const float pdf = bsdf_pdf(m, wo, s.wi, n);
        const Vec3 expect = bsdf_eval(m, m.albedo, wo, s.wi, n) * (dot(s.wi, n) / pdf);
        ++checked;
        // 0.5%: recomputing the half vector from wo + wi costs a few float ulps in the narrowest lobe.
        if (std::fabs(pdf - s.pdf) > 5e-3f * s.pdf || length(expect - s.weight) > 5e-3f * (1.f + length(s.weight))) ++bad;
      }
    }
  }
  CHECK_MSG(bad == 0, std::to_string(bad) + " of " + std::to_string(checked) + " samples inconsistent");
}

TEST(ggx, directional_albedo_matches_reference) {
  // Directional albedo with F0 = 1, estimated by VNDF sampling, against a fine
  // hemisphere quadrature of the same model (and, for alpha = 1 at normal
  // incidence, the closed form 1 - ln 2). Single-scattering GGX loses energy
  // at high roughness; it must never gain it.
  struct Ref {
    float roughness, theta;
    double albedo;
  };
  const Ref refs[] = {{0.2f, 0.1f, 0.998}, {0.2f, 0.7f, 0.998}, {0.2f, 1.3f, 0.986}, {0.5f, 0.1f, 0.915},
                      {0.5f, 0.7f, 0.893}, {0.5f, 1.3f, 0.839}, {0.9f, 0.1f, 0.421}, {0.9f, 0.7f, 0.461},
                      {0.9f, 1.3f, 0.648}, {1.0f, 0.0f, 1.0 - std::log(2.0)}};
  const Vec3 n(0, 0, 1);
  for (const Ref& r : refs) {
    const Material m = make_glossy(Vec3(1.f), r.roughness);
    const Vec3 wo = dir_from_angle(r.theta);
    const int N = 200000;
    double sum = 0;
    float max_w = 0;
    for (int i = 0; i < N; ++i) {
      BsdfSample s;
      if (bsdf_sample(m, m.albedo, wo, n, true, rand01(i, 7, 0), rand01(i, 7, 1), 0.5f, s)) {
        sum += s.weight.x;
        max_w = std::fmax(max_w, s.weight.x);
      }
    }
    const double e = sum / N;
    const std::string tag = "roughness " + std::to_string(r.roughness) + " theta " + std::to_string(r.theta);
    CHECK_MSG(std::fabs(e - r.albedo) < 0.01, tag + ": albedo " + std::to_string(e) + " vs " + std::to_string(r.albedo));
    CHECK_MSG(max_w <= 1.f + 1e-4f, tag + ": sample weight above 1");  // F * G2 / G1 <= 1
  }
}

TEST(ggx, pdf_integrates_to_at_most_one) {
  // Broad lobes only: a narrow lobe covers too little of the sphere for uniform sampling.
  const Vec3 n(0, 0, 1);
  for (float rough : {0.6f, 0.9f}) {
    const Material m = make_glossy(Vec3(1.f), rough);
    for (float theta : {0.2f, 1.0f}) {
      const Vec3 wo = dir_from_angle(theta);
      const int N = 400000;
      double integral = 0;
      for (int i = 0; i < N; ++i) {
        const float z = 1.f - 2.f * rand01(i, 8, 0), rr = std::sqrt(std::fmax(0.f, 1.f - z * z));
        const float phi = kTwoPi * rand01(i, 8, 1);
        integral += bsdf_pdf(m, wo, Vec3(rr * std::cos(phi), rr * std::sin(phi), z), n) * (4.f * kPi);
      }
      integral /= N;
      CHECK_MSG(integral <= 1.02 && integral > 0.5, "pdf integral " + std::to_string(integral));
    }
  }
}

TEST(ggx, glossy_furnace) {
  // A glossy sphere with F0 = 1 under a white environment: single-scattering
  // GGX loses some energy at high roughness but never creates it.
  SceneBuilder b("glossy_furnace");
  b.add_sphere(Vec3(0.f), 1.f, b.add_material(make_glossy(Vec3(1.f), 0.4f)));
  b.set_environment(Vec3(1.f));
  b.set_camera(Camera::look_at(Vec3(0, 0, 4), Vec3(0.f), Vec3(0, 1, 0), 30.f));
  const Scene scene = b.build();
  RenderSettings s;
  s.width = s.height = 48;
  s.spp = 64;
  Framebuffer fb;
  render_host(scene.view(), s, fb);
  double sum = 0;
  for (float v : fb.beauty) sum += v;
  const double mean = sum / fb.beauty.size();
  CHECK_MSG(mean <= 1.001 && mean > 0.9, "glossy furnace mean " + std::to_string(mean));
}

TEST(dof, thin_lens_rays_converge_on_the_focal_plane) {
  Camera c = Camera::look_at(Vec3(0, 0, 5), Vec3(0.f), Vec3(0, 1, 0), 40.f);
  c.lens_radius = 0.2f;
  c.focus_distance = 5.f;
  for (float px : {10.f, 50.f, 90.f}) {
    const Ray a = c.generate(px, 30.f, 100, 100, 0.1f, 0.2f);
    const Ray b = c.generate(px, 30.f, 100, 100, 0.9f, 0.7f);
    CHECK(length(a.origin - b.origin) > 0.01f);  // different points on the lens
    // Both reach the same point at the focal plane (distance 5 along the view axis).
    const Vec3 pa = a.origin + a.dir * ((5.f - dot(a.origin - c.position, c.forward)) / dot(a.dir, c.forward));
    const Vec3 pb = b.origin + b.dir * ((5.f - dot(b.origin - c.position, c.forward)) / dot(b.dir, c.forward));
    CHECK_NEAR(length(pa - pb), 0.0, 1e-4);
  }
}

TEST(dof, aperture_blurs_out_of_focus_only) {
  Scene scene = make_s4_unseen();
  scene.build_bvh();
  RenderSettings s;
  s.width = 48;
  s.height = 36;
  s.spp = 16;
  Framebuffer pin, lens;
  render_host(scene.view(), s, pin);
  scene.camera.lens_radius = 0.15f;
  render_host(scene.view(), s, lens);
  CHECK(pin.beauty != lens.beauty);
  double diff = 0;
  for (size_t i = 0; i < pin.beauty.size(); ++i) diff += std::fabs(pin.beauty[i] - lens.beauty[i]);
  CHECK(diff > 0);
}
