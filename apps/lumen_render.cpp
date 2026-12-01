// lumen_render: render one image of a scene with a chosen back end, optionally denoised.
//
//   lumen_render --scene s1_cornell --backend host --res 256 --spp 64 --png out.png
//   lumen_render --scene demo --backend gpu --res 512 --spp 1 --denoise models/lumen_unet.lwt --png demo.png
//
// Prints a summary line (or a JSON object with --json) with render time and
// ray throughput. Timing excludes file I/O.
//
// With --denoise the learned denoiser (python/src/lumen, exported with lumen-export-weights) runs
// in-process on the rendered frame: CUDA kernels on the GPU back end, the CPU reference otherwise.
// Its guides come from a separate anti-aliased AOV pass (--aov-spp, default 16), as in the
// training data (tools/make_dataset.py), and --png/--exr then hold the denoised image.
#include <cstdio>
#include <exception>
#include <memory>
#include <string>

#include "cli.h"
#include "lumen/denoise/denoise_cpu.h"
#include "lumen/denoise/weights.h"
#include "lumen/io/exr.h"
#include "lumen/io/png.h"
#include "lumen/render/cpu_render.h"
#include "lumen/render/host_render.h"
#include "lumen/scene/json.h"
#include "lumen/scene/loader.h"
#include "lumen/version.h"
#if defined(LUMEN_HAS_CUDA)
#include "lumen/gpu/gpu_render.h"
#endif
#if defined(LUMEN_HAS_GPU_DENOISER)
#include "lumen/gpu/denoise_gpu.h"
#endif

using namespace lumen;

namespace {

void usage() {
  std::printf(
      "usage: lumen_render --scene NAME [options]\n"
      "  --scene NAME          built-in scene (--list-scenes) or a path to a .json scene file\n"
      "  --triangles N         S3 triangle count (default 1000)\n"
      "  --scene-seed K        S3 layout seed (default 1)\n"
      "  --backend host|cpu|gpu  renderer back end (host = serial reference, cpu = multithreaded,\n"
      "                        gpu = CUDA)\n"
      "  --threads N           CPU back end threads (default: all; 1 = single-thread benchmark)\n"
      "  --progress            print render progress to stderr (CPU back end)\n"
      "  --res WxH | --width W --height H   (default 256x256)\n"
      "  --spp N               samples per pixel (default 16)\n"
      "  --seed S              random stream (default 0)\n"
      "  --max-depth D         maximum bounces (default 8)\n"
      "  --rr-depth R          Russian roulette from bounce R (default 3)\n"
      "  --clamp C             clamp sample luminance (default off)\n"
      "  --no-nee              BSDF sampling only\n"
      "  --no-bvh              brute-force triangle intersection\n"
      "  --kernel tuned|simple GPU kernel variant (default tuned)\n"
      "  --block WxH           GPU block shape (default 16x8)\n"
      "  --frame I --frames N  use frame I of the scene's N-frame orbit camera\n"
      "  --aperture R          thin-lens aperture radius (default 0 = pinhole)\n"
      "  --focus D             focus distance (default: distance to the look-at point)\n"
      "  --denoise PATH.lwt    denoise the render with a learned model (lumen-export-weights)\n"
      "  --aov-spp N           samples of the denoiser's albedo/normal/depth pass (default 16)\n"
      "  --denoise-device gpu|cpu  where the denoiser runs (default: gpu on the GPU back end)\n"
      "  --exr PATH            beauty (denoised with --denoise) as half-float EXR\n"
      "  --out-dir DIR         DIR/beauty.exr, albedo.exr, normal.exr, depth.exr\n"
      "  --png PATH            tonemapped beauty preview (denoised with --denoise)\n"
      "  --png-noisy PATH      tonemapped preview of the render before denoising\n"
      "  --png-aov PREFIX      albedo/normal/depth previews (PREFIX_albedo.png, ...)\n"
      "  --exposure STOPS      preview exposure (default 0)\n"
      "  --json                print stats as JSON\n"
      "  --list-scenes, --version\n");
}

void write_png(const std::string& path, const std::vector<float>& rgb, int w, int h, float exposure) {
  const auto px = tonemap_srgb8(rgb.data(), static_cast<size_t>(w) * h, exposure);
  if (!write_png_rgb8(path, w, h, px.data())) throw std::runtime_error("cannot write " + path);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    lumen_cli::Args args(argc, argv, {"no-nee", "no-bvh", "json", "list-scenes", "version", "help", "progress"});
    if (args.has("version")) {
      std::printf("lumen %s (cuda: %s)\n", version_string(), built_with_cuda() ? "yes" : "no");
      std::printf("cpu back end: %d threads, %s\n", cpu_default_threads(), cpu_threading_backend());
#if defined(LUMEN_HAS_CUDA)
      if (gpu::available()) {
        const gpu::DeviceInfo d = gpu::device_info();
        std::printf("gpu: %s (sm_%d%d, %d SMs, %.1f GiB), driver %d, runtime %d\n", d.name.c_str(), d.sm_major,
                    d.sm_minor, d.multiprocessors, d.total_bytes / 1073741824.0, d.driver_version, d.runtime_version);
      } else {
        std::printf("gpu: no CUDA device available\n");
      }
#endif
#if defined(LUMEN_HAS_GPU_DENOISER)
      std::printf("denoiser: CUDA tensor-core kernels and CPU reference\n");
#else
      std::printf("denoiser: CPU reference only\n");
#endif
      return 0;
    }
    if (args.has("list-scenes")) {
      for (const auto& n : builtin_scene_names()) std::printf("%s\n", n.c_str());
      return 0;
    }
    if (args.has("help") || !args.has("scene")) {
      usage();
      return args.has("help") ? 0 : 1;
    }

    BuiltinOptions bo;
    bo.triangles = static_cast<uint32_t>(args.integer("triangles", 1000));
    bo.seed = static_cast<uint32_t>(args.integer("scene-seed", 1));
    Scene scene = load_scene(args.str("scene"), bo);
    if (args.has("frame")) {
      scene.camera = scene.orbit.camera_at(static_cast<int>(args.integer("frame", 0)),
                                           static_cast<int>(args.integer("frames", 1)));
    }
    // Thin lens (FR-18): aperture radius and focus distance in scene units.
    if (args.has("aperture")) scene.camera.lens_radius = static_cast<float>(args.real("aperture", 0.0));
    if (args.has("focus")) scene.camera.focus_distance = static_cast<float>(args.real("focus", 1.0));

    // Load the model before rendering so a bad path fails fast.
    std::unique_ptr<denoise::Network> net;
    if (args.has("denoise")) net.reset(new denoise::Network(denoise::load_weights(args.str("denoise"))));

    const bool use_bvh = !args.has("no-bvh");
    if (use_bvh) scene.build_bvh();
    if (use_bvh && scene.has_bvh() && !args.has("json")) {
      const BvhStats& b = scene.bvh_stats;
      std::printf("bvh: %zu triangles, %u nodes, %u leaves, depth %u, max leaf %u, SAH cost %.1f, %.1f ms, %.2f MB\n",
                  scene.triangles.size(), b.nodes, b.leaves, b.max_depth, b.max_leaf_size, b.sah_cost, b.build_ms,
                  b.bytes / 1e6);
    }

    int w = 256, h = 256;
    if (args.has("res")) lumen_cli::parse_resolution(args.str("res"), w, h);
    w = static_cast<int>(args.integer("width", w));
    h = static_cast<int>(args.integer("height", h));

    RenderSettings s;
    s.width = static_cast<uint32_t>(w);
    s.height = static_cast<uint32_t>(h);
    s.spp = static_cast<uint32_t>(args.integer("spp", 16));
    s.seed = static_cast<uint32_t>(args.integer("seed", 0));
    s.max_depth = static_cast<uint32_t>(args.integer("max-depth", 8));
    s.rr_depth = static_cast<uint32_t>(args.integer("rr-depth", 3));
    s.clamp = static_cast<float>(args.real("clamp", 0.0));
    if (args.has("no-nee")) s.flags |= kFlagNoNee;

    const std::string backend = args.str("backend", "host");
    Framebuffer fb;
    RenderStats st;
    int cpu_threads = 1;
    std::string device = backend == "gpu" ? "" : "cpu";  // GPU: filled in below from the CUDA runtime
    bool emulated = false;  // true only for the CPU emulation of CUDA (-DLUMEN_CUDA_EMU=ON)
    CpuOptions co;
#if defined(LUMEN_HAS_CUDA)
    std::unique_ptr<gpu::GpuRenderer> gpu_renderer;
#endif
    if (backend == "host") {
      st = render_host(scene.view(use_bvh), s, fb);
    } else if (backend == "cpu") {
      co.threads = static_cast<int>(args.integer("threads", 0));
      cpu_threads = co.threads > 0 ? co.threads : cpu_default_threads();
      if (args.has("progress"))
        co.progress = [](double f) { std::fprintf(stderr, "\rrendering %3.0f%%%s", 100.0 * f, f >= 1.0 ? "\n" : ""); };
      st = render_cpu(scene.view(use_bvh), s, fb, co);
#if defined(LUMEN_HAS_CUDA)
    } else if (backend == "gpu") {
      cpu_threads = 0;  // not a CPU render
      device = gpu::device_info().name;
#if defined(LUMEN_HAS_CUDA_EMU)
      emulated = true;
#endif
      gpu::GpuOptions go;
      go.use_bvh = use_bvh;
      go.kernel = args.str("kernel", "tuned") == "simple" ? gpu::Kernel::kSimple : gpu::Kernel::kTuned;
      if (args.has("block")) {
        int bx = 16, by = 8;
        lumen_cli::parse_resolution(args.str("block"), bx, by);
        go.block_x = bx;
        go.block_y = by;
      }
      gpu_renderer.reset(new gpu::GpuRenderer(scene, go));
      st = gpu_renderer->render(s, fb);
#endif
    } else {
      std::fprintf(stderr, "unknown or unavailable back end: %s\n", backend.c_str());
      return 1;
    }

    // Learned denoiser.
    std::vector<float> noisy;
    double aov_ms = 0.0, denoise_ms = 0.0;
    std::string denoise_device;
    if (net) {
      const uint32_t aov_spp = static_cast<uint32_t>(args.integer("aov-spp", 16));
      if (aov_spp > 0) {
        RenderSettings sa = s;
        sa.spp = aov_spp;
        sa.seed = s.seed + 1022u;  // the AOV stream of tools/make_dataset.py's seed rule
        Framebuffer aov;
        RenderStats as;
        if (backend == "host") as = render_aov_host(scene.view(use_bvh), sa, aov);
        else if (backend == "cpu") as = render_aov_cpu(scene.view(use_bvh), sa, aov, co);
#if defined(LUMEN_HAS_CUDA)
        else as = gpu_renderer->render_aov(sa, aov);
#endif
        aov_ms = as.milliseconds;
        fb.albedo = std::move(aov.albedo);
        fb.normal = std::move(aov.normal);
        fb.depth = std::move(aov.depth);
      }
      std::string want = args.str("denoise-device", backend == "gpu" ? "gpu" : "cpu");
      std::vector<float> out;
      denoise::DenoiseStats ds;
#if defined(LUMEN_HAS_GPU_DENOISER)
      if (want == "gpu" && gpu::available()) {
        gpu::Denoiser dn(*net);
        ds = dn.denoise(fb, out);
        denoise_device = gpu::device_info().name;
      } else
#endif
      {
        if (want == "gpu") std::fprintf(stderr, "note: no CUDA denoiser in this build/machine, using the CPU reference\n");
        ds = denoise::denoise_cpu(*net, fb, out, static_cast<int>(args.integer("threads", 0)));
        denoise_device = "cpu";
      }
      denoise_ms = ds.milliseconds;
      noisy = std::move(fb.beauty);
      fb.beauty = std::move(out);
    }

    if (args.has("json")) {
      std::printf("{\"scene\": \"%s\", \"backend\": \"%s\", \"threads\": %d, \"width\": %d, \"height\": %d, \"spp\": %u, "
                  "\"seed\": %u, \"ms\": %.3f, \"rays\": %llu, \"mrays_per_s\": %.3f, \"device\": \"%s\", "
                  "\"emulated\": %s",
                  scene.name.c_str(), backend.c_str(), cpu_threads, w, h, s.spp, s.seed, st.milliseconds,
                  static_cast<unsigned long long>(st.rays), st.mrays_per_second(), device.c_str(),
                  emulated ? "true" : "false");
      if (net)  // paths can hold backslashes (Windows): quote them as JSON strings
        std::printf(", \"denoiser\": %s, \"denoise_device\": %s, \"aov_ms\": %.3f, \"denoise_ms\": %.3f",
                    json::quote(args.str("denoise")).c_str(), json::quote(denoise_device).c_str(), aov_ms, denoise_ms);
      std::printf("}\n");
    } else {
      const std::string label = backend == "cpu" ? "cpu x" + std::to_string(cpu_threads) : backend;
      std::printf("%s [%s] %dx%d, %u spp: %.1f ms, %.1f Mrays, %.1f Mrays/s\n", scene.name.c_str(), label.c_str(), w, h,
                  s.spp, st.milliseconds, st.rays / 1e6, st.mrays_per_second());
      if (net)
        std::printf("denoised [%s]: %.2f ms (+ %.2f ms AOV pass); end to end %.2f ms\n", denoise_device.c_str(),
                    denoise_ms, aov_ms, st.milliseconds + aov_ms + denoise_ms);
    }

    std::map<std::string, std::string> attrs = {{"lumenScene", scene.name},
                                                {"lumenBackend", backend},
                                                {"lumenSpp", std::to_string(s.spp)},
                                                {"lumenSeed", std::to_string(s.seed)},
                                                {"lumenVersion", version_string()}};
    if (net) attrs["lumenDenoiser"] = args.str("denoise");
    if (args.has("exr")) write_exr_rgb(args.str("exr"), w, h, fb.beauty.data(), attrs);
    if (args.has("out-dir")) write_render_outputs(args.str("out-dir"), fb, attrs);

    const float exposure = static_cast<float>(args.real("exposure", 0.0));
    if (args.has("png")) write_png(args.str("png"), fb.beauty, w, h, exposure);
    if (args.has("png-noisy")) write_png(args.str("png-noisy"), net ? noisy : fb.beauty, w, h, exposure);
    if (args.has("png-aov")) {
      const std::string p = args.str("png-aov");
      const auto a = tonemap_srgb8(fb.albedo.data(), fb.pixel_count(), 0.f);
      const auto n = normals_to_rgb8(fb.normal.data(), fb.pixel_count());
      const auto d = grey_to_rgb8(fb.depth.data(), fb.pixel_count());
      if (!write_png_rgb8(p + "_albedo.png", w, h, a.data()) || !write_png_rgb8(p + "_normal.png", w, h, n.data()) ||
          !write_png_rgb8(p + "_depth.png", w, h, d.data()))
        throw std::runtime_error("cannot write AOV previews " + p);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
