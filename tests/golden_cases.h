// Golden-image cases shared by the host and GPU regression tests (#34).
#pragma once

#include <string>
#include <vector>

#include "lumen/core/integrator.h"
#include "lumen/io/half.h"
#include "lumen/scene/builtin.h"

struct GoldenCase {
  std::string name;   // file stem in tests/golden/
  std::string scene;  // built-in scene
  lumen::BuiltinOptions options;
  lumen::RenderSettings settings;
  double host_tolerance;  // MAE as a fraction of the mean, host renderer vs golden
  double gpu_tolerance;   // GPU vs golden (FMA and device math differ in the last bits)
};

inline std::vector<GoldenCase> golden_cases() {
  lumen::RenderSettings s;
  s.width = 64;
  s.height = 48;
  s.spp = 32;
  s.seed = 1234;
  lumen::BuiltinOptions tri;
  tri.triangles = 2000;
  tri.seed = 5;
  // Same toolchain gives bit-identical host images; the tolerances absorb
  // other compilers' math libraries (host) and FMA contraction (GPU).
  return {
      {"s0_furnace", "s0_furnace", {}, s, 0.002, 0.005},
      {"s1_cornell", "s1_cornell", {}, s, 0.005, 0.01},
      {"s2_mirror_glass", "s2_mirror_glass", {}, s, 0.005, 0.01},
      {"s3_triangles", "s3_triangles", tri, s, 0.005, 0.01},
      {"s4_unseen", "s4_unseen", {}, s, 0.005, 0.01},
  };
}

inline lumen::Scene load_golden_scene(const GoldenCase& g) {
  lumen::Scene scene = lumen::make_builtin_scene(g.scene, g.options);
  scene.build_bvh();
  return scene;
}

// What a value looks like after a round trip through a half-float EXR.
inline float half_round(float v) {
  if (v > lumen::kHalfMax) v = lumen::kHalfMax;
  if (v < -lumen::kHalfMax) v = -lumen::kHalfMax;
  return lumen::half_to_float(lumen::float_to_half(v));
}
