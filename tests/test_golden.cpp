// Golden-image regression suite (#34, PDD §12).
//
// Small renders of S0-S4 at fixed seeds live in tests/golden/. A change that
// moves them beyond tolerance fails here and must be explained in the PR.
// Regenerate with tools/update_goldens.py (or LUMEN_UPDATE_GOLDENS=1
// build/tests/lumen_tests golden.).
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "golden_cases.h"
#include "lumen/io/exr.h"
#include "lumen/render/host_render.h"
#include "lumen/render/metrics.h"
#include "test_framework.h"

using namespace lumen;

namespace {

bool update_mode() {
  const char* v = std::getenv("LUMEN_UPDATE_GOLDENS");
  return v && v[0] == '1';
}

std::string golden_path(const std::string& name) {
  return (std::filesystem::path(LUMEN_GOLDEN_DIR) / (name + ".exr")).string();
}

}  // namespace

TEST(golden, host_renders_match_goldens) {
  for (const GoldenCase& g : golden_cases()) {
    const Scene scene = load_golden_scene(g);
    Framebuffer fb;
    render_host(scene.view(), g.settings, fb);
    const std::string path = golden_path(g.name);
    if (update_mode()) {
      std::filesystem::create_directories(LUMEN_GOLDEN_DIR);
      write_exr_rgb(path, fb.width, fb.height, fb.beauty.data(),
                    {{"lumenGolden", g.name}, {"lumenSpp", std::to_string(g.settings.spp)},
                     {"lumenSeed", std::to_string(g.settings.seed)}});
      std::printf("    updated %s\n", path.c_str());
      continue;
    }
    if (!std::filesystem::exists(path)) {
      CHECK_MSG(false, "missing golden " + path + " (run tools/update_goldens.py)");
      continue;
    }
    const ExrImage golden = read_exr(path);
    CHECK_MSG(golden.width == fb.width && golden.height == fb.height, g.name + ": size changed");
    std::vector<float> fresh = fb.beauty;
    for (float& v : fresh) v = half_round(v);
    const ImageDiff d = compare_images(fresh, golden.interleave({"R", "G", "B"}));
    CHECK_MSG(d.mae_fraction <= g.host_tolerance, g.name + ": MAE " + std::to_string(100 * d.mae_fraction) +
                                                      "% of mean, tolerance " + std::to_string(100 * g.host_tolerance) +
                                                      "%");
  }
}
