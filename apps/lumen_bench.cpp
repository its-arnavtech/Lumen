// lumen_bench: PoC experiment harnesses. Each prints one JSON object per
// measurement on stdout; tools/run_poc.py adds the environment block and
// writes the CSVs under results/.
//
//   lumen_bench parity     --scene s1_cornell [--res 256] [--spp 1024] [--diff-dir DIR] [--debug-paths 64]   (E2)
//   lumen_bench throughput --scene s2_mirror_glass [--res 512] [--spp 64] [--repeats 3]                       (E3)
//   lumen_bench bvh        [--counts 1000,10000,100000,1000000] [--rays 100000] [--brute-max 100000]           (E4)
//   lumen_bench blocks     [--scene s3_triangles --triangles 100000] [--res 512] [--spp 16]                    (#27)
//   lumen_bench sweep      [--backends gpu,host] [--scenes ...] [--res 128,256,512] [--spp 1,4,16,64]
//                          [--triangles 1000,...] [--repeats 3] [--host-repeats 1] [--host-max-paths N]        (#33)
//
// The CPU side: "host" / "cpu_1_thread" is the serial reference renderer, "cpu" /
// "cpu_all_threads" the multithreaded CPU back end (#10, --threads N to cap it).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "cli.h"
#include "lumen/io/exr.h"
#include "lumen/render/cpu_render.h"
#include "lumen/render/host_render.h"
#include "lumen/render/metrics.h"
#include "lumen/scene/builtin.h"
#include "lumen/scene/loader.h"
#if defined(LUMEN_HAS_CUDA)
#include "lumen/gpu/gpu_render.h"
#endif

using namespace lumen;

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

std::vector<uint32_t> parse_list(const std::string& s) {
  std::vector<uint32_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(static_cast<uint32_t>(std::stoul(item)));
  return out;
}

struct Summary {
  double median = 0, lo = 0, hi = 0;
};
Summary summarize(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  Summary s;
  if (v.empty()) return s;
  s.lo = v.front();
  s.hi = v.back();
  s.median = v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
  return s;
}

RenderSettings settings_from(const lumen_cli::Args& a, int def_res, uint32_t def_spp) {
  int w = def_res, h = def_res;
  if (a.has("res")) lumen_cli::parse_resolution(a.str("res"), w, h);
  RenderSettings s;
  s.width = static_cast<uint32_t>(w);
  s.height = static_cast<uint32_t>(h);
  s.spp = static_cast<uint32_t>(a.integer("spp", def_spp));
  s.seed = static_cast<uint32_t>(a.integer("seed", 0));
  s.max_depth = static_cast<uint32_t>(a.integer("max-depth", 8));
  return s;
}

#if defined(LUMEN_HAS_CUDA)
// True if two debug paths visit the same primitives with matching values.
bool same_path(const PathDebug& a, const PathDebug& b, int& first_diff) {
  const uint32_t n = std::min(a.count, b.count);
  for (uint32_t i = 0; i < n; ++i) {
    const PathVertex &x = a.v[i], &y = b.v[i];
    const bool differ = x.kind != y.kind || x.index != y.index || length(x.p - y.p) > 1e-3f ||
                        length(x.throughput - y.throughput) > 1e-3f * (1.f + length(x.throughput));
    if (differ) {
      first_diff = static_cast<int>(i);
      return false;
    }
  }
  first_diff = a.count == b.count ? -1 : static_cast<int>(n);
  return a.count == b.count;
}
#endif

// ----------------------------------------------------------------------------- E2
int parity(const lumen_cli::Args& a) {
#if !defined(LUMEN_HAS_CUDA)
  (void)a;
  std::fprintf(stderr, "parity needs the CUDA back end\n");
  return 1;
#else
  const std::string name = a.str("scene", "s1_cornell");
  Scene scene = load_scene(name);
  scene.build_bvh();
  const RenderSettings s = settings_from(a, 256, 1024);
  Framebuffer host, dev;
  const RenderStats hs = render_host(scene.view(), s, host);
  gpu::GpuRenderer gpu(scene);
  const RenderStats gs = gpu.render(s, dev);
  const ImageDiff d = compare_images(dev.beauty, host.beauty);
  const ImageDiff dn = compare_images(dev.normal, host.normal);

  // Single-path bisecting: how many sampled paths take a different route?
  const uint32_t n_debug = static_cast<uint32_t>(a.integer("debug-paths", 256));
  uint32_t diverged = 0;
  int example_pixel = -1, example_vertex = -1;
  for (uint32_t k = 0; k < n_debug; ++k) {
    const uint32_t px = static_cast<uint32_t>(rand01(k, 1, 0) * s.width) % s.width;
    const uint32_t py = static_cast<uint32_t>(rand01(k, 1, 1) * s.height) % s.height;
    const uint32_t sample = static_cast<uint32_t>(rand01(k, 1, 2) * s.spp) % s.spp;
    PathDebug hd, gd;
    Aov aov;
    trace_path(scene.view(), s, px, py, sample, &aov, &hd);
    gpu.debug_path(s, px, py, sample, gd);
    int first = -1;
    if (!same_path(hd, gd, first)) {
      ++diverged;
      if (example_pixel < 0) {
        example_pixel = static_cast<int>(py * s.width + px);
        example_vertex = first;
      }
    }
  }
  if (a.has("diff-dir")) {
    const std::string dir = a.str("diff-dir");
    std::filesystem::create_directories(dir);
    write_exr_rgb(dir + "/" + name + "_host.exr", host.width, host.height, host.beauty.data());
    write_exr_rgb(dir + "/" + name + "_gpu.exr", dev.width, dev.height, dev.beauty.data());
    const std::vector<float> diff = abs_difference(dev.beauty, host.beauty);
    write_exr_rgb(dir + "/" + name + "_absdiff.exr", dev.width, dev.height, diff.data());
  }
  std::printf("{\"experiment\": \"e2\", \"scene\": \"%s\", \"width\": %u, \"height\": %u, \"spp\": %u, "
              "\"mae\": %.9g, \"mean\": %.9g, \"mae_pct\": %.6f, \"rmse\": %.9g, \"normal_mae\": %.9g, "
              "\"host_ms\": %.3f, \"gpu_ms\": %.3f, \"host_rays\": %llu, \"gpu_rays\": %llu, "
              "\"debug_paths\": %u, \"debug_paths_diverged\": %u, \"example_pixel\": %d, \"example_vertex\": %d}\n",
              name.c_str(), s.width, s.height, s.spp, d.mae, d.mean_ref, 100.0 * d.mae_fraction, d.rmse, dn.mae,
              hs.milliseconds, gs.milliseconds, static_cast<unsigned long long>(hs.rays),
              static_cast<unsigned long long>(gs.rays), n_debug, diverged, example_pixel, example_vertex);
  return 0;
#endif
}

// ----------------------------------------------------------------------------- E3
#if defined(LUMEN_HAS_CUDA)
gpu::GpuOptions gpu_options_from(const lumen_cli::Args& a) {
  gpu::GpuOptions o;
  o.kernel = a.str("kernel", "tuned") == "simple" ? gpu::Kernel::kSimple : gpu::Kernel::kTuned;
  if (a.has("block")) {
    int bx = 16, by = 8;
    lumen_cli::parse_resolution(a.str("block"), bx, by);
    o.block_x = bx;
    o.block_y = by;
  }
  return o;
}
#endif

int throughput(const lumen_cli::Args& a) {
  const std::string name = a.str("scene", "s2_mirror_glass");
  BuiltinOptions bo;
  bo.triangles = static_cast<uint32_t>(a.integer("triangles", 1000));
  Scene scene = load_scene(name, bo);
  scene.build_bvh();
  const RenderSettings s = settings_from(a, 512, 64);
  const int repeats = static_cast<int>(a.integer("repeats", 3));
  const std::string backends = a.str("backends", "gpu,host");
  auto report = [&](const char* backend, const std::vector<double>& ms, uint64_t rays) {
    const Summary t = summarize(ms);
    std::printf("{\"experiment\": \"e3\", \"scene\": \"%s\", \"backend\": \"%s\", \"width\": %u, \"height\": %u, "
                "\"spp\": %u, \"repeats\": %d, \"ms_median\": %.3f, \"ms_min\": %.3f, \"ms_max\": %.3f, "
                "\"rays\": %llu, \"mrays_per_s\": %.3f}\n",
                name.c_str(), backend, s.width, s.height, s.spp, repeats, t.median, t.lo, t.hi,
                static_cast<unsigned long long>(rays), static_cast<double>(rays) / (t.median * 1e3));
    std::fflush(stdout);
    return t.median;
  };
#if defined(LUMEN_HAS_CUDA)
  if (backends.find("gpu") != std::string::npos) {
    gpu::GpuRenderer gpu(scene, gpu_options_from(a));
    Framebuffer fb;
    gpu.render(s, fb);  // warm-up (module load, clocks)
    std::vector<double> ms;
    uint64_t rays = 0;
    for (int r = 0; r < repeats; ++r) {
      const RenderStats st = gpu.render(s, fb);
      ms.push_back(st.milliseconds);
      rays = st.rays;
    }
    report("gpu", ms, rays);
  }
#endif
  if (backends.find("host") != std::string::npos) {
    Framebuffer fb;
    std::vector<double> ms;
    uint64_t rays = 0;
    for (int r = 0; r < repeats; ++r) {
      const RenderStats st = render_host(scene.view(), s, fb);
      ms.push_back(st.milliseconds);
      rays = st.rays;
    }
    report("cpu_1_thread", ms, rays);
  }
  if (backends.find("host") != std::string::npos || backends.find("cpu") != std::string::npos) {
    CpuOptions co;
    co.threads = static_cast<int>(a.integer("threads", 0));
    Framebuffer fb;
    std::vector<double> ms;
    uint64_t rays = 0;
    for (int r = 0; r < repeats; ++r) {
      const RenderStats st = render_cpu(scene.view(), s, fb, co);
      ms.push_back(st.milliseconds);
      rays = st.rays;
    }
    // Row name says how many threads ran, so a capped run cannot pass as "all threads".
    report(co.threads > 0 ? ("cpu_" + std::to_string(co.threads) + "_threads").c_str() : "cpu_all_threads", ms, rays);
  }
  return 0;
}

// ----------------------------------------------------------------------------- E4
int bvh_scaling(const lumen_cli::Args& a) {
  const std::vector<uint32_t> counts = parse_list(a.str("counts", "1000,10000,100000,1000000"));
  const uint32_t n_rays = static_cast<uint32_t>(a.integer("rays", 100000));
  const uint32_t brute_max = static_cast<uint32_t>(a.integer("brute-max", 100000));
  const uint32_t seed = static_cast<uint32_t>(a.integer("ray-seed", 7));
  const std::vector<Ray> rays = make_s3_probe_rays(n_rays, seed);
  for (uint32_t count : counts) {
    Scene scene = make_s3_triangles(count, 1);
    scene.build_bvh();
    const SceneView bvh_view = scene.view(true), brute_view = scene.view(false);

    auto trace_host = [&](const SceneView& v, std::vector<uint32_t>& ids, std::vector<float>& ts) {
      ids.assign(rays.size(), kInvalidIndex);
      ts.assign(rays.size(), 0.f);
      const auto t0 = Clock::now();
      for (size_t i = 0; i < rays.size(); ++i) {
        float tmax = kInfinity;
        uint32_t best = kInvalidIndex;
        if (closest_triangle(v, rays[i], 0.f, tmax, best)) {
          ids[i] = triangle_id(v, best);
          ts[i] = tmax;
        }
      }
      return ms_since(t0);
    };

    std::vector<uint32_t> bvh_ids, brute_ids;
    std::vector<float> bvh_t, brute_t;
    const double bvh_ms = trace_host(bvh_view, bvh_ids, bvh_t);
    double brute_ms = -1;
    long long mismatches = -1;
    uint32_t hits = 0;
    for (uint32_t id : bvh_ids) hits += id != kInvalidIndex;
    if (count <= brute_max) {
      brute_ms = trace_host(brute_view, brute_ids, brute_t);
      mismatches = 0;
      for (size_t i = 0; i < rays.size(); ++i) mismatches += (bvh_ids[i] != brute_ids[i] || bvh_t[i] != brute_t[i]);
    }

    double gpu_bvh_ms = -1, gpu_brute_ms = -1;
    long long gpu_mismatches = -1;
#if defined(LUMEN_HAS_CUDA)
    {
      gpu::GpuRenderer gpu(scene);
      std::vector<uint32_t> ids;
      std::vector<float> ts;
      gpu.query_triangles(rays, ids, ts);  // warm-up
      gpu_bvh_ms = gpu.query_triangles(rays, ids, ts);
      gpu_mismatches = 0;
      for (size_t i = 0; i < rays.size(); ++i) gpu_mismatches += ids[i] != bvh_ids[i];
      if (count <= brute_max) {
        gpu::GpuOptions o;
        o.use_bvh = false;
        gpu.set_options(o);
        gpu_brute_ms = gpu.query_triangles(rays, ids, ts);
      }
    }
#endif
    const double per = 1e6 / static_cast<double>(rays.size());  // ms total -> ns per ray
    std::printf("{\"experiment\": \"e4\", \"triangles\": %u, \"rays\": %u, \"hits\": %u, \"build_ms\": %.3f, "
                "\"bvh_nodes\": %u, \"bvh_bytes\": %zu, \"bvh_depth\": %u, \"sah_cost\": %.3f, "
                "\"host_bvh_ns_per_ray\": %.3f, \"host_brute_ns_per_ray\": %.3f, \"host_speedup\": %.3f, "
                "\"mismatches_bvh_vs_brute\": %lld, \"gpu_bvh_ns_per_ray\": %.4f, \"gpu_brute_ns_per_ray\": %.4f, "
                "\"gpu_vs_host_mismatches\": %lld}\n",
                count, n_rays, hits, scene.bvh_stats.build_ms, scene.bvh_stats.nodes, scene.bvh_stats.bytes,
                scene.bvh_stats.max_depth, scene.bvh_stats.sah_cost, bvh_ms * per, brute_ms < 0 ? -1.0 : brute_ms * per,
                brute_ms < 0 ? -1.0 : brute_ms / bvh_ms, mismatches, gpu_bvh_ms < 0 ? -1.0 : gpu_bvh_ms * per,
                gpu_brute_ms < 0 ? -1.0 : gpu_brute_ms * per, gpu_mismatches);
    std::fflush(stdout);
  }
  return 0;
}

std::vector<std::string> split_strings(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  return out;
}

// ----------------------------------------------------------------------------- sweeps (RQ1, RQ2)
// One measurement per (backend, scene, triangles, resolution, spp). The host
// back end skips cells above --host-max-paths (they would take hours single-
// threaded); skipped cells are still reported so the CSV shows the full grid.
int sweep(const lumen_cli::Args& a) {
  const std::vector<std::string> backends = split_strings(a.str("backends", "gpu,host"));
  const std::vector<std::string> scenes = split_strings(a.str("scenes", "s2_mirror_glass,s3_triangles"));
  const std::vector<uint32_t> spps = parse_list(a.str("spp", "1,4,16,64"));
  const std::vector<uint32_t> resolutions = parse_list(a.str("res", "128,256,512"));
  const std::vector<uint32_t> triangle_counts = parse_list(a.str("triangles", "1000,10000,100000,1000000"));
  const int repeats = static_cast<int>(a.integer("repeats", 3));
  const int host_repeats = static_cast<int>(a.integer("host-repeats", 1));
  const uint64_t host_max_paths = static_cast<uint64_t>(a.integer("host-max-paths", 4000000));
  const uint64_t cpu_max_paths = static_cast<uint64_t>(a.integer("cpu-max-paths", host_max_paths));
  const int cpu_threads = static_cast<int>(a.integer("threads", 0));
  for (const std::string& scene_name : scenes) {
    const bool is_s3 = scene_name == "s3_triangles";
    const std::vector<uint32_t> tri_list = is_s3 ? triangle_counts : std::vector<uint32_t>{0};
    for (uint32_t tris : tri_list) {
      BuiltinOptions bo;
      if (is_s3) bo.triangles = tris;
      Scene scene = load_scene(scene_name, bo);
      scene.build_bvh();
#if defined(LUMEN_HAS_CUDA)
      std::unique_ptr<gpu::GpuRenderer> gpu;
#endif
      for (const std::string& backend : backends) {
        for (uint32_t res : resolutions) {
          for (uint32_t spp : spps) {
            RenderSettings s;
            s.width = s.height = res;
            s.spp = spp;
            const uint64_t paths = uint64_t(res) * res * spp;
            std::vector<double> ms;
            uint64_t rays = 0;
            bool skipped = false;
            Framebuffer fb;
            if (backend == "cpu") {
              // Multithreaded CPU back end: same skip rule, but it affords much more.
              if (paths > cpu_max_paths) {
                skipped = true;
              } else {
                CpuOptions co;
                co.threads = cpu_threads;
                for (int r = 0; r < host_repeats; ++r) {
                  const RenderStats st = render_cpu(scene.view(), s, fb, co);
                  ms.push_back(st.milliseconds);
                  rays = st.rays;
                }
              }
            } else if (backend == "host") {
              if (paths > host_max_paths) {
                skipped = true;
              } else {
                for (int r = 0; r < host_repeats; ++r) {
                  const RenderStats st = render_host(scene.view(), s, fb);
                  ms.push_back(st.milliseconds);
                  rays = st.rays;
                }
              }
#if defined(LUMEN_HAS_CUDA)
            } else if (backend == "gpu") {
              if (!gpu) gpu = std::make_unique<gpu::GpuRenderer>(scene);
              gpu->render(s, fb);  // warm-up
              for (int r = 0; r < repeats; ++r) {
                const RenderStats st = gpu->render(s, fb);
                ms.push_back(st.milliseconds);
                rays = st.rays;
              }
#endif
            } else {
              skipped = true;
            }
            const Summary t = summarize(ms);
            std::printf("{\"experiment\": \"sweep\", \"backend\": \"%s\", \"scene\": \"%s\", \"triangles\": %zu, "
                        "\"resolution\": %u, \"spp\": %u, \"paths\": %llu, \"repeats\": %d, \"skipped\": %s, "
                        "\"ms_median\": %.4f, \"ms_min\": %.4f, \"ms_max\": %.4f, \"rays\": %llu, \"mrays_per_s\": %.3f}\n",
                        backend.c_str(), scene_name.c_str(), scene.triangles.size(), res, spp,
                        static_cast<unsigned long long>(paths), backend == "gpu" ? repeats : host_repeats, skipped ? "true" : "false", t.median, t.lo, t.hi,
                        static_cast<unsigned long long>(rays), skipped || t.median <= 0 ? 0.0 : rays / (t.median * 1e3));
            std::fflush(stdout);
          }
        }
      }
    }
  }
  return 0;
}

// ----------------------------------------------------------------------------- #27 launch configuration
// Kernel registers / local memory / occupancy, then render time per block shape.
int blocks(const lumen_cli::Args& a) {
#if !defined(LUMEN_HAS_CUDA)
  (void)a;
  std::fprintf(stderr, "blocks needs the CUDA back end\n");
  return 1;
#else
  BuiltinOptions bo;
  bo.triangles = static_cast<uint32_t>(a.integer("triangles", 100000));
  const std::string name = a.str("scene", "s3_triangles");
  Scene scene = load_scene(name, bo);
  BvhBuildOptions bvh_opts;
  bvh_opts.max_leaf_size = static_cast<int>(a.integer("max-leaf", bvh_opts.max_leaf_size));
  bvh_opts.intersect_cost = static_cast<float>(a.real("intersect-cost", bvh_opts.intersect_cost));
  bvh_opts.traversal_cost = static_cast<float>(a.real("traversal-cost", bvh_opts.traversal_cost));
  scene.build_bvh(bvh_opts);
  const RenderSettings s = settings_from(a, 512, static_cast<uint32_t>(a.integer("spp", 16)));
  const int repeats = static_cast<int>(a.integer("repeats", 3));
  gpu::GpuRenderer gpu(scene);
  const gpu::KernelInfo ki = gpu.kernel_info();
  std::printf("{\"experiment\": \"kernel_info\", \"registers\": %d, \"local_bytes\": %zu, \"suggested_block\": %d, "
              "\"occupancy_16x8\": %.3f, \"bvh_nodes\": %u, \"bvh_max_leaf\": %u, \"sah_cost\": %.2f}\n",
              ki.registers, ki.local_bytes, ki.suggested_block, ki.occupancy, scene.bvh_stats.nodes,
              scene.bvh_stats.max_leaf_size, scene.bvh_stats.sah_cost);
  const int shapes[][2] = {{8, 4}, {8, 8}, {16, 4}, {16, 8}, {32, 2}, {32, 4}, {16, 16}, {32, 8}, {8, 16}, {64, 2}};
  for (const auto& sh : shapes) {
    if (sh[0] * sh[1] > ki.max_threads_per_block) continue;  // above the kernel's __launch_bounds__
    gpu::GpuOptions o = gpu.options();
    o.block_x = sh[0];
    o.block_y = sh[1];
    gpu.set_options(o);
    Framebuffer fb;
    gpu.render(s, fb);  // warm-up
    std::vector<double> ms;
    uint64_t rays = 0;
    for (int r = 0; r < repeats; ++r) {
      const RenderStats st = gpu.render(s, fb);
      ms.push_back(st.milliseconds);
      rays = st.rays;
    }
    const Summary t = summarize(ms);
    const gpu::KernelInfo k = gpu.kernel_info();
    std::printf("{\"experiment\": \"blocks\", \"scene\": \"%s\", \"triangles\": %zu, \"block_x\": %d, \"block_y\": %d, "
                "\"occupancy\": %.3f, \"ms_median\": %.3f, \"ms_min\": %.3f, \"ms_max\": %.3f, \"mrays_per_s\": %.2f}\n",
                name.c_str(), scene.triangles.size(), sh[0], sh[1], k.occupancy, t.median, t.lo, t.hi,
                rays / (t.median * 1e3));
    std::fflush(stdout);
  }
  return 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::printf("usage: lumen_bench parity|throughput|bvh [options]  (see the header of apps/lumen_bench.cpp)\n");
      return 1;
    }
    const std::string cmd = argv[1];
    lumen_cli::Args args(argc - 1, argv + 1, {});
    if (cmd == "parity") return parity(args);
    if (cmd == "throughput") return throughput(args);
    if (cmd == "bvh") return bvh_scaling(args);
    if (cmd == "blocks") return blocks(args);
    if (cmd == "sweep") return sweep(args);
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
