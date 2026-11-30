// GPU renders against the golden images (#34).
#include <filesystem>
#include <string>
#include <vector>

#include "golden_cases.h"
#include "lumen/gpu/gpu_render.h"
#include "lumen/io/exr.h"
#include "lumen/render/metrics.h"
#include "test_framework.h"

using namespace lumen;

TEST(golden_gpu, gpu_renders_match_goldens) {
  for (const gpu::Kernel kernel : {gpu::Kernel::kTuned, gpu::Kernel::kSimple}) {
    for (const GoldenCase& g : golden_cases()) {
      const std::string path = (std::filesystem::path(LUMEN_GOLDEN_DIR) / (g.name + ".exr")).string();
      if (!std::filesystem::exists(path)) {
        CHECK_MSG(false, "missing golden " + path);
        continue;
      }
      const Scene scene = load_golden_scene(g);
      gpu::GpuOptions o;
      o.kernel = kernel;
      gpu::GpuRenderer r(scene, o);
      Framebuffer fb;
      r.render(g.settings, fb);
      std::vector<float> fresh = fb.beauty;
      for (float& v : fresh) v = half_round(v);
      const ImageDiff d = compare_images(fresh, read_exr(path).interleave({"R", "G", "B"}));
      CHECK_MSG(d.mae_fraction <= g.gpu_tolerance,
                g.name + (kernel == gpu::Kernel::kSimple ? " (simple kernel)" : "") + ": MAE " +
                    std::to_string(100 * d.mae_fraction) + "% of mean");
    }
  }
}
