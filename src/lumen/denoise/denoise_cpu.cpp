#include "lumen/denoise/denoise_cpu.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace lumen {
namespace denoise {

namespace {

// Planar fp32 tensor, channels x height x width.
struct Tensor {
  int c = 0, h = 0, w = 0;
  std::vector<float> d;
  void resize(int c_, int h_, int w_) {
    c = c_;
    h = h_;
    w = w_;
    d.assign(static_cast<size_t>(c) * h * w, 0.f);
  }
  float* plane(int ch) { return d.data() + static_cast<size_t>(ch) * h * w; }
  const float* plane(int ch) const { return d.data() + static_cast<size_t>(ch) * h * w; }
};

int resolve_threads(int threads) {
#if defined(_OPENMP)
  return threads > 0 ? threads : omp_get_max_threads();
#else
  (void)threads;
  return 1;
#endif
}

// Zero-padded "same" convolution, optional LeakyReLU. Parallel over output channels.
void conv(const Conv& cv, const Tensor& in, Tensor& out, bool activate, float slope, int threads) {
  if (cv.in != in.c) throw std::logic_error("denoise_cpu: channel mismatch in " + cv.name);
  const int H = in.h, W = in.w, pad = cv.k / 2;
  out.resize(cv.out, H, W);
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
  for (int o = 0; o < cv.out; ++o) {
    float* op = out.plane(o);
    std::fill(op, op + static_cast<size_t>(H) * W, cv.bias[o]);
    for (int i = 0; i < cv.in; ++i) {
      const float* ip = in.plane(i);
      for (int ky = 0; ky < cv.k; ++ky) {
        for (int kx = 0; kx < cv.k; ++kx) {
          const float wv = cv.w(o, i, ky, kx);
          const int dy = ky - pad, dx = kx - pad;
          const int x0 = std::max(0, -dx), x1 = std::min(W, W - dx);
          for (int y = std::max(0, -dy); y < std::min(H, H - dy); ++y) {
            float* orow = op + static_cast<size_t>(y) * W;
            const float* irow = ip + static_cast<size_t>(y + dy) * W + dx;
            for (int x = x0; x < x1; ++x) orow[x] += wv * irow[x];
          }
        }
      }
    }
    if (activate)
      for (size_t p = 0; p < static_cast<size_t>(H) * W; ++p) op[p] = op[p] >= 0.f ? op[p] : op[p] * slope;
  }
  (void)threads;
}

void maxpool2(const Tensor& in, Tensor& out) {
  out.resize(in.c, in.h / 2, in.w / 2);
  for (int ch = 0; ch < in.c; ++ch) {
    const float* ip = in.plane(ch);
    float* op = out.plane(ch);
    for (int y = 0; y < out.h; ++y)
      for (int x = 0; x < out.w; ++x) {
        const float* a = ip + static_cast<size_t>(2 * y) * in.w + 2 * x;
        op[static_cast<size_t>(y) * out.w + x] = std::max(std::max(a[0], a[1]), std::max(a[in.w], a[in.w + 1]));
      }
  }
}

// [skip, nearest-upsampled lower] along channels.
void upsample_concat(const Tensor& skip, const Tensor& lower, Tensor& out) {
  out.resize(skip.c + lower.c, skip.h, skip.w);
  std::copy(skip.d.begin(), skip.d.end(), out.d.begin());
  for (int ch = 0; ch < lower.c; ++ch) {
    const float* lp = lower.plane(ch);
    float* op = out.plane(skip.c + ch);
    for (int y = 0; y < out.h; ++y)
      for (int x = 0; x < out.w; ++x)
        op[static_cast<size_t>(y) * out.w + x] = lp[static_cast<size_t>(y / 2) * lower.w + x / 2];
  }
}

}  // namespace

float frame_depth_scale(const Framebuffer& in) {
  float m = 0.f;
  for (float v : in.depth) m = std::max(m, v);
  return std::max(m, 1e-6f);
}

DenoiseStats denoise_cpu(const Network& net, const Framebuffer& in, std::vector<float>& out_rgb, int threads) {
  const auto t0 = std::chrono::steady_clock::now();
  threads = resolve_threads(threads);
  const int H = in.height, W = in.width, s = net.stride();
  const int Hp = (H + s - 1) / s * s, Wp = (W + s - 1) / s * s;
  const int F = feature_count(net);
  const float depth_scale = net.depth_normalize ? frame_depth_scale(in) : 1.f;

  // Features with replicate padding on the bottom and right edges (F.pad mode="replicate").
  Tensor x;
  x.resize(F, Hp, Wp);
  std::vector<float> f(static_cast<size_t>(F));
  for (int y = 0; y < Hp; ++y)
    for (int xx = 0; xx < Wp; ++xx) {
      const size_t src = static_cast<size_t>(std::min(y, H - 1)) * W + std::min(xx, W - 1);
      pixel_features(net, in.beauty.data(), in.albedo.data(), in.normal.data(), in.depth.data(), src, depth_scale,
                     f.data());
      for (int ch = 0; ch < F; ++ch) x.plane(ch)[static_cast<size_t>(y) * Wp + xx] = f[static_cast<size_t>(ch)];
    }

  const float slope = net.leaky_slope;
  size_t ci = 0;
  Tensor a, b;
  conv(net.convs[ci++], x, a, true, slope, threads);
  std::vector<Tensor> skips(1);
  conv(net.convs[ci++], a, skips[0], true, slope, threads);
  for (int l = 0; l < net.depth - 1; ++l) {
    Tensor pooled, next;
    maxpool2(skips.back(), pooled);
    conv(net.convs[ci++], pooled, a, true, slope, threads);
    conv(net.convs[ci++], a, next, true, slope, threads);
    skips.push_back(std::move(next));
  }
  Tensor cur = std::move(skips.back());
  skips.pop_back();
  for (int l = net.depth - 2; l >= 0; --l) {
    Tensor cat, next;
    upsample_concat(skips.back(), cur, cat);
    skips.pop_back();
    conv(net.convs[ci++], cat, a, true, slope, threads);
    conv(net.convs[ci++], a, next, true, slope, threads);
    cur = std::move(next);
  }
  Tensor y;
  conv(net.convs[ci++], cur, y, false, slope, threads);

  out_rgb.assign(static_cast<size_t>(W) * H * 3, 0.f);
  for (int py = 0; py < H; ++py)
    for (int px = 0; px < W; ++px) {
      const size_t pp = static_cast<size_t>(py) * Wp + px, i = static_cast<size_t>(py) * W + px;
      const float enc[3] = {y.plane(0)[pp], y.plane(1)[pp], y.plane(2)[pp]};
      decode_pixel(net, enc, in.albedo.data(), i, &out_rgb[3 * i]);
    }
  DenoiseStats st;
  st.milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return st;
}

}  // namespace denoise
}  // namespace lumen
