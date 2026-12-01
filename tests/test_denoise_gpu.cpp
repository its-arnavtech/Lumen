// Native denoiser on the GPU (tensor-core kernels) against the fp32 CPU reference.
#include <cmath>
#include <string>

#include "denoise_fixtures.h"
#include "lumen/denoise/denoise_cpu.h"
#include "lumen/gpu/denoise_gpu.h"
#include "lumen/gpu/gpu_render.h"
#include "lumen/scene/builtin.h"
#include "test_framework.h"

using namespace lumen;
using namespace lumen_test;

namespace {

// fp16 activations: compare with a relative tolerance plus a floor scaled to the image.
bool close_enough(const std::vector<float>& gpu, const std::vector<float>& cpu, double rel, std::string& why) {
  if (gpu.size() != cpu.size()) {
    why = "size differs";
    return false;
  }
  double peak = 0.0;
  for (float v : cpu) peak = std::max(peak, static_cast<double>(std::fabs(v)));
  const double floor = 0.01 * peak + 1e-6;
  double worst = 0.0;
  size_t at = 0;
  for (size_t i = 0; i < cpu.size(); ++i) {
    if (!std::isfinite(gpu[i])) {
      why = "non-finite output at " + std::to_string(i);
      return false;
    }
    const double e = std::fabs(gpu[i] - cpu[i]) / (std::fabs(cpu[i]) + floor);
    if (e > worst) worst = e, at = i;
  }
  why = "max error " + std::to_string(worst) + " at " + std::to_string(at) + " (gpu " + std::to_string(gpu[at]) +
        ", cpu " + std::to_string(cpu[at]) + ")";
  return worst < rel;
}

}  // namespace

TEST(denoise_gpu, matches_the_cpu_reference_on_the_fixture) {
  if (!gpu::available()) return;
  const Framebuffer frame = fixture_frame();
  for (const char* variant : {"log1p_depthnorm", "plain_nodepth"}) {
    const denoise::Network net = denoise::load_weights(denoiser_fixture(std::string(variant) + ".lwt"));
    std::vector<float> cpu, out;
    denoise::denoise_cpu(net, frame, cpu);
    gpu::Denoiser dn(net);
    const denoise::DenoiseStats st = dn.denoise(frame, out);
    std::string why;
    CHECK_MSG(close_enough(out, cpu, 0.03, why), std::string(variant) + ": " + why);
    CHECK(st.milliseconds > 0.0 && st.peak_bytes > 0);
  }
}

TEST(denoise_gpu, rendered_frame_of_odd_size_and_repeated_calls) {
  if (!gpu::available()) return;
  // A real render (S2: glass, mirror, checker) at a size that is not a multiple of the stride or of
  // the 128-pixel GEMM tile, through a deeper network than the fixture's.
  Scene scene = make_builtin_scene("s2_mirror_glass");
  scene.build_bvh();
  gpu::GpuRenderer renderer(scene);
  RenderSettings s;
  s.width = 133;
  s.height = 77;
  s.spp = 4;
  Framebuffer fb;
  renderer.render(s, fb);
  const denoise::Network net = denoise::load_weights(denoiser_fixture("log1p_depthnorm.lwt"));
  std::vector<float> cpu, a, b;
  denoise::denoise_cpu(net, fb, cpu);
  gpu::Denoiser dn(net);
  dn.denoise(fb, a);
  std::string why;
  CHECK_MSG(close_enough(a, cpu, 0.03, why), why);
  dn.denoise(fb, b);
  CHECK(a == b);  // deterministic: no atomics in the arithmetic path
  // Switching resolution reallocates; going back must give the same image again.
  Framebuffer small = fb;
  small.resize(16, 8);
  std::vector<float> c;
  dn.denoise(small, c);
  CHECK(c.size() == 16 * 8 * 3);
  dn.denoise(fb, b);
  CHECK(a == b);
  const std::vector<double> times = dn.benchmark(1, 3);
  CHECK(times.size() == 3 && times[0] > 0.0);
}
