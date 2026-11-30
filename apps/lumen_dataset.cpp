// lumen_dataset: render dataset frames in the data-contract layout (FR-7, FR-8).
//
//   lumen_dataset --scene s1_cornell --out data/toy --frames 0:10 --total-frames 60 --res 256
//                 [--seeds 8] [--noisy-spp 1] [--ref-spp 2048] [--aov-spp 16] [--base-seed 1000]
//                 [--backend gpu|cpu|host] [--threads N] [--skip-existing]
//
// For every frame f in [A, B) of an N-frame orbit around the scene:
//   <out>/<scene>/<f:04d>/albedo.exr normal.exr depth.exr   one anti-aliased AOV pass (aov_spp samples)
//   <out>/<scene>/<f:04d>/beauty_s<k>.exr                   k = 0..seeds-1, noisy_spp samples each
//   <out>/<scene>/<f:04d>/ref.exr                           ref_spp samples, same estimator (FR-7)
//   <out>/<scene>/<f:04d>/frame.json                        written last: marks the frame complete
//
// Seeds are a pure function of the frame (see frame_seed), so the same
// arguments regenerate a bit-identical dataset on the same back end.
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include "cli.h"
#include "lumen/io/exr.h"
#include "lumen/render/cpu_render.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/loader.h"
#include "lumen/version.h"
#if defined(LUMEN_HAS_CUDA)
#include "lumen/gpu/gpu_render.h"
#endif

using namespace lumen;

namespace {

constexpr uint32_t kStreamsPerFrame = 1024;
constexpr uint32_t kAovStream = 1022;
constexpr uint32_t kRefStream = 1023;

// seed = base + 1024 * frame + stream; noisy render k uses stream k.
uint32_t frame_seed(uint32_t base, uint32_t frame, uint32_t stream) { return base + kStreamsPerFrame * frame + stream; }

std::string frame_dir_name(uint32_t f) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%04u", f);
  return buf;
}

void parse_range(const std::string& s, uint32_t& a, uint32_t& b) {
  const size_t c = s.find(':');
  if (c == std::string::npos) {
    a = static_cast<uint32_t>(std::stoul(s));
    b = a + 1;
  } else {
    a = static_cast<uint32_t>(std::stoul(s.substr(0, c)));
    b = static_cast<uint32_t>(std::stoul(s.substr(c + 1)));
  }
  if (b <= a) throw std::runtime_error("empty frame range " + s);
}

class Renderer {
 public:
  Renderer(const Scene& scene, const std::string& backend, int cpu_threads = 0)
      : scene_(scene), backend_(backend) {
    cpu_.threads = cpu_threads;
#if defined(LUMEN_HAS_CUDA)
    if (backend == "gpu") gpu_ = std::make_unique<gpu::GpuRenderer>(scene_);
#endif
    if (backend != "host" && backend != "cpu" && backend != "gpu") throw std::runtime_error("unknown back end " + backend);
#if !defined(LUMEN_HAS_CUDA)
    if (backend == "gpu") throw std::runtime_error("this build has no CUDA back end");
#endif
  }
  void set_camera(const Camera& c) {
    scene_.camera = c;
#if defined(LUMEN_HAS_CUDA)
    if (gpu_) gpu_->set_camera(c);
#endif
  }
  RenderStats beauty(const RenderSettings& s, Framebuffer& fb) {
#if defined(LUMEN_HAS_CUDA)
    if (gpu_) return gpu_->render(s, fb);
#endif
    if (backend_ == "cpu") return render_cpu(scene_.view(), s, fb, cpu_);
    return render_host(scene_.view(), s, fb);
  }
  RenderStats aov(const RenderSettings& s, Framebuffer& fb) {
#if defined(LUMEN_HAS_CUDA)
    if (gpu_) return gpu_->render_aov(s, fb);
#endif
    if (backend_ == "cpu") return render_aov_cpu(scene_.view(), s, fb, cpu_);
    return render_aov_host(scene_.view(), s, fb);
  }

 private:
  Scene scene_;
  std::string backend_;
  CpuOptions cpu_;
#if defined(LUMEN_HAS_CUDA)
  std::unique_ptr<gpu::GpuRenderer> gpu_;
#endif
};

std::string vec_json(const Vec3& v) {
  char buf[96];
  std::snprintf(buf, sizeof(buf), "[%.6f, %.6f, %.6f]", v.x, v.y, v.z);
  return buf;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    lumen_cli::Args a(argc, argv, {"skip-existing", "static-camera", "help"});
    if (a.has("help") || !a.has("scene") || !a.has("out")) {
      std::printf("usage: lumen_dataset --scene NAME --out DIR --frames A:B --total-frames N [--res WxH]\n"
                  "       [--seeds 8] [--noisy-spp 1] [--ref-spp 2048] [--aov-spp 16] [--base-seed 1000]\n"
                  "       [--max-depth 8] [--rr-depth 3] [--backend gpu|cpu|host] [--threads N] [--skip-existing]\n"
                  "       [--triangles N --scene-seed K] [--name LABEL] [--static-camera]   (see the header of apps/lumen_dataset.cpp)\n");
      return a.has("help") ? 0 : 1;
    }
    BuiltinOptions bo;
    bo.triangles = static_cast<uint32_t>(a.integer("triangles", 1000));
    bo.seed = static_cast<uint32_t>(a.integer("scene-seed", 1));
    Scene scene = load_scene(a.str("scene"), bo);
    scene.build_bvh();
    if (a.has("name")) scene.name = a.str("name");  // output folder / label (the dataset config key)

    uint32_t first = 0, last = 1;
    parse_range(a.str("frames", "0:1"), first, last);
    const uint32_t total = static_cast<uint32_t>(a.integer("total-frames", last));
    int w = 256, h = 256;
    if (a.has("res")) lumen_cli::parse_resolution(a.str("res"), w, h);
    const uint32_t seeds = static_cast<uint32_t>(a.integer("seeds", 8));
    const uint32_t noisy_spp = static_cast<uint32_t>(a.integer("noisy-spp", 1));
    const uint32_t ref_spp = static_cast<uint32_t>(a.integer("ref-spp", 2048));
    const uint32_t aov_spp = static_cast<uint32_t>(a.integer("aov-spp", 16));
    const uint32_t base = static_cast<uint32_t>(a.integer("base-seed", 1000));
    const std::string backend = a.str("backend", "gpu");
    const std::string out = a.str("out");
    if (seeds > kAovStream) throw std::runtime_error("too many seeds per frame");

    RenderSettings s;
    s.width = static_cast<uint32_t>(w);
    s.height = static_cast<uint32_t>(h);
    s.max_depth = static_cast<uint32_t>(a.integer("max-depth", 8));
    s.rr_depth = static_cast<uint32_t>(a.integer("rr-depth", 3));

    Renderer renderer(scene, backend, static_cast<int>(a.integer("threads", 0)));
    for (uint32_t f = first; f < last; ++f) {
      const std::string dir = (std::filesystem::path(out) / scene.name / frame_dir_name(f)).string();
      const std::string marker = (std::filesystem::path(dir) / "frame.json").string();
      if (a.has("skip-existing") && std::filesystem::exists(marker)) {
        std::printf("{\"scene\": \"%s\", \"frame\": %u, \"skipped\": true}\n", scene.name.c_str(), f);
        std::fflush(stdout);
        continue;
      }
      std::filesystem::create_directories(dir);
      std::filesystem::remove(marker);
      // --static-camera keeps the scene's own camera (hero stills) instead of the orbit path.
      const Camera cam = a.has("static-camera") ? scene.camera
                                                : scene.orbit.camera_at(static_cast<int>(f), static_cast<int>(total));
      renderer.set_camera(cam);
      const auto t0 = std::chrono::steady_clock::now();
      auto attrs = [&](const char* kind, uint32_t seed, uint32_t spp) {
        return std::map<std::string, std::string>{{"lumenScene", scene.name},  {"lumenFrame", std::to_string(f)},
                                                  {"lumenKind", kind},         {"lumenSeed", std::to_string(seed)},
                                                  {"lumenSpp", std::to_string(spp)}, {"lumenBackend", backend},
                                                  {"lumenVersion", version_string()}};
      };

      Framebuffer fb;
      double gpu_ms = 0;
      uint64_t rays = 0;
      s.spp = aov_spp;
      s.seed = frame_seed(base, f, kAovStream);
      RenderStats st = renderer.aov(s, fb);
      gpu_ms += st.milliseconds;
      write_frame_aovs(dir, fb, attrs("aov", s.seed, s.spp));

      for (uint32_t k = 0; k < seeds; ++k) {
        s.spp = noisy_spp;
        s.seed = frame_seed(base, f, k);
        st = renderer.beauty(s, fb);
        gpu_ms += st.milliseconds;
        rays += st.rays;
        write_frame_beauty(dir, k, fb, attrs("noisy", s.seed, s.spp));
      }

      s.spp = ref_spp;
      s.seed = frame_seed(base, f, kRefStream);
      st = renderer.beauty(s, fb);
      const double ref_ms = st.milliseconds;
      gpu_ms += st.milliseconds;
      rays += st.rays;
      write_frame_reference(dir, fb, attrs("reference", s.seed, s.spp));
      const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

      std::ofstream m(marker);
      m << "{\n  \"scene\": \"" << scene.name << "\",\n  \"frame\": " << f << ",\n  \"total_frames\": " << total
        << ",\n  \"resolution\": [" << w << ", " << h << "],\n  \"camera\": {\"position\": " << vec_json(cam.position)
        << ", \"forward\": " << vec_json(cam.forward) << ", \"up\": " << vec_json(cam.up)
        << ", \"tan_half_fov\": " << cam.tan_half_fov << "},\n  \"seeds\": {\"noisy\": [";
      for (uint32_t k = 0; k < seeds; ++k) m << (k ? ", " : "") << frame_seed(base, f, k);
      m << "], \"aov\": " << frame_seed(base, f, kAovStream) << ", \"reference\": " << frame_seed(base, f, kRefStream)
        << "},\n  \"spp\": {\"noisy\": " << noisy_spp << ", \"aov\": " << aov_spp << ", \"reference\": " << ref_spp
        << "},\n  \"render_ms\": " << gpu_ms << ",\n  \"reference_ms\": " << ref_ms << ",\n  \"wall_ms\": " << wall_ms
        << ",\n  \"rays\": " << rays << ",\n  \"backend\": \"" << backend << "\",\n  \"renderer_version\": \""
        << version_string() << "\"\n}\n";
      m.close();
      std::printf("{\"scene\": \"%s\", \"frame\": %u, \"render_ms\": %.1f, \"reference_ms\": %.1f, \"wall_ms\": %.1f, "
                  "\"rays\": %llu}\n",
                  scene.name.c_str(), f, gpu_ms, ref_ms, wall_ms, static_cast<unsigned long long>(rays));
      std::fflush(stdout);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
