// lumen_compare: compare two EXR images (PoC E2 metric and friends).
//
//   lumen_compare test.exr reference.exr [--diff diff.exr] [--channels R,G,B] [--json]
//
// Prints MAE as a fraction of the reference mean (the E2 criterion), RMSE,
// max absolute error and linear PSNR (peak 1).
#include <cstdio>
#include <exception>
#include <sstream>
#include <string>
#include <vector>

#include "cli.h"
#include "lumen/io/exr.h"
#include "lumen/render/metrics.h"

using namespace lumen;

int main(int argc, char** argv) {
  try {
    lumen_cli::Args args(argc, argv, {"json"});
    if (args.positional().size() != 2) {
      std::printf("usage: lumen_compare TEST.exr REFERENCE.exr [--diff OUT.exr] [--channels R,G,B] [--json]\n");
      return 1;
    }
    const ExrImage a = read_exr(args.positional()[0]);
    const ExrImage b = read_exr(args.positional()[1]);
    if (a.width != b.width || a.height != b.height) throw std::runtime_error("image sizes differ");
    std::vector<std::string> names;
    if (args.has("channels")) {
      std::stringstream ss(args.str("channels"));
      std::string item;
      while (std::getline(ss, item, ',')) names.push_back(item);
    } else {
      for (const auto& kv : b.channels) names.push_back(kv.first);
      if (b.has("R") && b.has("G") && b.has("B")) names = {"R", "G", "B"};
    }
    const std::vector<float> va = a.interleave(names), vb = b.interleave(names);
    const ImageDiff d = compare_images(va, vb);
    if (args.has("diff")) {
      const std::vector<float> diff = abs_difference(va, vb);
      std::vector<ExrChannelView> views;
      for (size_t c = 0; c < names.size(); ++c)
        views.push_back({names[c], diff.data() + c, static_cast<int>(names.size())});
      write_exr(args.str("diff"), a.width, a.height, views);
    }
    if (args.has("json")) {
      std::printf("{\"mae\": %.9g, \"mean_ref\": %.9g, \"mae_pct\": %.6f, \"rmse\": %.9g, \"max_abs\": %.9g, \"psnr\": %.4f}\n",
                  d.mae, d.mean_ref, 100.0 * d.mae_fraction, d.rmse, d.max_abs, d.psnr);
    } else {
      std::printf("MAE %.6g (%.4f%% of mean %.6g), RMSE %.6g, max |diff| %.6g, PSNR %.2f dB\n", d.mae,
                  100.0 * d.mae_fraction, d.mean_ref, d.rmse, d.max_abs, d.psnr);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
