// Image comparison metrics for the PoC harnesses (linear values).
// The full evaluation harness (tonemapped PSNR/SSIM, #25) lives on the Python side.
#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace lumen {

struct ImageDiff {
  double mae = 0.0;          // mean |a - b|
  double mean_ref = 0.0;     // mean of b
  double mae_fraction = 0.0; // mae / mean_ref (PoC E2 metric)
  double rmse = 0.0;
  double max_abs = 0.0;
  double psnr = 0.0;         // 10 log10(peak^2 / mse), peak = 1 (linear)
};

inline ImageDiff compare_images(const std::vector<float>& a, const std::vector<float>& b) {
  ImageDiff d;
  if (a.size() != b.size() || a.empty()) return d;
  double abs_sum = 0, sq_sum = 0, ref_sum = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double e = static_cast<double>(a[i]) - b[i];
    abs_sum += std::fabs(e);
    sq_sum += e * e;
    ref_sum += b[i];
    if (std::fabs(e) > d.max_abs) d.max_abs = std::fabs(e);
  }
  const double n = static_cast<double>(a.size());
  d.mae = abs_sum / n;
  d.mean_ref = ref_sum / n;
  d.mae_fraction = d.mean_ref > 0 ? d.mae / d.mean_ref : 0.0;
  const double mse = sq_sum / n;
  d.rmse = std::sqrt(mse);
  d.psnr = mse > 0 ? 10.0 * std::log10(1.0 / mse) : INFINITY;
  return d;
}

inline std::vector<float> abs_difference(const std::vector<float>& a, const std::vector<float>& b) {
  std::vector<float> d(a.size());
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) d[i] = std::fabs(a[i] - b[i]);
  return d;
}

}  // namespace lumen
