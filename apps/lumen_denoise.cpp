// lumen_denoise: run the learned denoiser (native C++/CUDA) on frames in the data-contract layout.
//
//   lumen_denoise --weights M.lwt --frame data/v1/gallery/0003 --out OUT/gallery/0003
//   lumen_denoise --weights M.lwt --data data/v1 --split test --out OUT       # every frame of a split
//
// Reads beauty_s<k>.exr, albedo.exr, normal.exr, depth.exr; writes denoised_s<k>.exr and timing.json
// (median of --repeats synchronized runs after --warmup, CUDA events on the GPU) in the layout
// tools/evaluate.py, tools/run_e7.py and the replay viewer read: OUT/<scene>/<frame>/.
#include <algorithm>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "cli.h"
#include "lumen/denoise/denoise_cpu.h"
#include "lumen/denoise/weights.h"
#include "lumen/io/exr.h"
#include "lumen/scene/json.h"
#include "lumen/version.h"
#if defined(LUMEN_HAS_CUDA)
#include "lumen/gpu/gpu_render.h"
#endif
#if defined(LUMEN_HAS_GPU_DENOISER)
#include "lumen/gpu/denoise_gpu.h"
#endif

using namespace lumen;
namespace fs = std::filesystem;

namespace {

void usage() {
  std::printf(
      "usage: lumen_denoise --weights M.lwt (--frame DIR | --data ROOT [--split S]) --out DIR [options]\n"
      "  --weights PATH        model exported with lumen-export-weights\n"
      "  --frame DIR           one frame directory; outputs go to --out\n"
      "  --data ROOT           dataset root: every <scene>/<frame> (or the manifest's --split)\n"
      "  --split train|val|test  frames of one split (needs ROOT/manifest.json)\n"
      "  --out DIR             output directory (dataset mode: DIR/<scene>/<frame>/)\n"
      "  --seed K              noisy seed to denoise (default 0)\n"
      "  --device gpu|cpu      default gpu when available\n"
      "  --warmup N --repeats N  timing runs (default 3 and 20; CPU default 0 and 1)\n");
}

std::string read_text(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string frame_id(int i) {
  char buf[16];
  std::snprintf(buf, sizeof buf, "%04d", i);
  return buf;
}

// (scene, frame) pairs of a split, for both manifest forms (python/src/lumen/manifest.py).
std::vector<std::pair<std::string, std::string>> split_frames(const fs::path& root, const std::string& split) {
  const json::Value m = json::parse(read_text(root / "manifest.json"));
  const json::Value* frames = m.find("frames");
  auto scene_frames = [&](const std::string& scene) {
    std::vector<std::string> ids;
    const json::Value* f = frames ? frames->find(scene) : nullptr;
    if (!f) return ids;
    if (f->is_number())
      for (int i = 0; i < static_cast<int>(f->number); ++i) ids.push_back(frame_id(i));
    else
      for (const json::Value& v : f->array) ids.push_back(v.string);
    return ids;
  };
  std::vector<std::pair<std::string, std::string>> out;
  const json::Value* splits = m.find("splits");
  if (splits && splits->find(split)) {
    for (const json::Value& r : splits->find(split)->array) {
      const std::string scene = r.find("scene")->string;
      const int lo = static_cast<int>(r.find("frames")->array[0].number), hi = static_cast<int>(r.find("frames")->array[1].number);
      for (const std::string& id : scene_frames(scene)) {
        const int i = std::atoi(id.c_str());
        if (i >= lo && i < hi) out.emplace_back(scene, id);
      }
    }
    return out;
  }
  const json::Value* scenes = m.find("scenes");
  if (!scenes || !scenes->find(split)) throw std::runtime_error("manifest has no split " + split);
  for (const json::Value& s : scenes->find(split)->array)
    for (const std::string& id : scene_frames(s.string)) out.emplace_back(s.string, id);
  return out;
}

Framebuffer load_frame(const fs::path& dir, int seed) {
  const ExrImage beauty = read_exr(frame_beauty_path(dir.string(), static_cast<uint32_t>(seed)));
  const ExrImage albedo = read_exr(frame_file_path(dir.string(), "albedo"));
  const ExrImage normal = read_exr(frame_file_path(dir.string(), "normal"));
  const ExrImage depth = read_exr(frame_file_path(dir.string(), "depth"));
  Framebuffer fb;
  fb.resize(beauty.width, beauty.height);
  fb.beauty = beauty.interleave({"R", "G", "B"});
  fb.albedo = albedo.interleave({"R", "G", "B"});
  fb.normal = normal.interleave({"R", "G", "B"});
  fb.depth = depth.has("Z") ? depth.channels.at("Z") : depth.channels.begin()->second;
  for (const ExrImage* im : {&albedo, &normal, &depth})
    if (im->width != fb.width || im->height != fb.height) throw std::runtime_error(dir.string() + ": AOV size differs from beauty");
  return fb;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : (v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    lumen_cli::Args args(argc, argv, {"help"});
    if (args.has("help") || !args.has("weights") || !args.has("out") || (!args.has("frame") && !args.has("data"))) {
      usage();
      return args.has("help") ? 0 : 1;
    }
    const denoise::Network net = denoise::load_weights(args.str("weights"));
    const int seed = static_cast<int>(args.integer("seed", 0));
    bool use_gpu = false;
#if defined(LUMEN_HAS_GPU_DENOISER)
    use_gpu = args.str("device", "gpu") == "gpu" && gpu::available();
    std::unique_ptr<gpu::Denoiser> gdn;
    if (use_gpu) gdn.reset(new gpu::Denoiser(net));
#endif
    const int warmup = static_cast<int>(args.integer("warmup", use_gpu ? 3 : 0));
    const int repeats = std::max(1, static_cast<int>(args.integer("repeats", use_gpu ? 20 : 1)));
    std::string device = "cpu";
#if defined(LUMEN_HAS_GPU_DENOISER)
    if (use_gpu) device = gpu::device_info().name;
#endif

    std::vector<std::pair<fs::path, fs::path>> jobs;  // (input frame dir, output dir)
    const fs::path out = args.str("out");
    if (args.has("frame")) {
      jobs.emplace_back(args.str("frame"), out);
    } else {
      const fs::path root = args.str("data");
      if (args.has("split")) {
        for (const auto& sf : split_frames(root, args.str("split")))
          jobs.emplace_back(root / sf.first / sf.second, out / sf.first / sf.second);
      } else {
        for (const auto& sd : fs::directory_iterator(root))
          if (sd.is_directory())
            for (const auto& fd : fs::directory_iterator(sd.path()))
              if (fd.is_directory() && fs::exists(fd.path() / ("beauty_s" + std::to_string(seed) + ".exr")))
                jobs.emplace_back(fd.path(), out / sd.path().filename() / fd.path().filename());
        std::sort(jobs.begin(), jobs.end());
      }
    }
    if (jobs.empty()) throw std::runtime_error("no frames to denoise");

    std::vector<double> all_ms;
    for (const auto& job : jobs) {
      const Framebuffer fb = load_frame(job.first, seed);
      std::vector<float> rgb;
      std::vector<double> ms;
      size_t peak = 0;
#if defined(LUMEN_HAS_GPU_DENOISER)
      if (use_gpu) {
        const denoise::DenoiseStats first = gdn->denoise(fb, rgb);
        peak = first.peak_bytes;
        ms = gdn->benchmark(warmup, repeats);
      } else
#endif
      {
        for (int i = 0; i < warmup + repeats; ++i) {
          const denoise::DenoiseStats ds = denoise::denoise_cpu(net, fb, rgb);
          if (i >= warmup) ms.push_back(ds.milliseconds);
        }
      }
      fs::create_directories(job.second);
      const std::string out_exr = (job.second / ("denoised_s" + std::to_string(seed) + ".exr")).string();
      write_exr_rgb(out_exr, fb.width, fb.height, rgb.data(),
                    {{"lumenKind", "denoised"}, {"lumenDenoiser", args.str("weights")}, {"lumenVersion", version_string()}});
      const double med = median(ms);
      all_ms.push_back(med);
      std::ofstream t(job.second / "timing.json");
      t << "{\n  \"method\": \"lumen_denoise\",\n  \"weights\": " << json::quote(args.str("weights"))
        << ",\n  \"frame_dir\": " << json::quote(job.first.string()) << ",\n  \"seed\": " << seed
        << ",\n  \"shape\": [" << fb.height << ", " << fb.width << "],\n  \"device\": " << json::quote(device)
        << ",\n  \"device_type\": \"" << (use_gpu ? "cuda" : "cpu") << "\",\n  \"precision\": \""
        << (use_gpu ? "fp16 storage, fp32 accumulate" : "fp32") << "\",\n  \"synchronized\": " << (use_gpu ? "true" : "false")
        << ",\n  \"timed\": \"features, network, decode on the device; excludes EXR I/O and host copies\""
        << ",\n  \"warmup\": " << warmup << ",\n  \"repeats\": " << ms.size() << ",\n  \"median_ms\": " << med
        << ",\n  \"min_ms\": " << *std::min_element(ms.begin(), ms.end())
        << ",\n  \"max_ms\": " << *std::max_element(ms.begin(), ms.end())
        << ",\n  \"peak_vram_gb\": " << peak / 1073741824.0 << ",\n  \"version\": " << json::quote(version_string())
        << "\n}\n";
    }
    std::printf("denoised %zu frame(s) on %s: median %.3f ms per frame\n", jobs.size(), device.c_str(), median(all_ms));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
