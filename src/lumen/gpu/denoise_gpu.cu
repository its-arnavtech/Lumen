// CUDA inference of the Lumen U-Net denoiser.
//
// Activations are NHWC fp16 with channel counts padded to multiples of 32 (padded channels carry
// zero weights, so they stay zero). The 3x3 convolutions are implicit GEMMs on tensor cores
// (WMMA 16x16x16, fp16 in, fp32 accumulate): M = pixels, N = output channels, K = 9 x input
// channels. Bias and LeakyReLU are fused into the epilogue, and the decoder's
// "nearest-upsample + concatenate" is fused into the convolution's input loads (the kernel reads
// the skip tensor at full resolution and the coarser tensor at half resolution), so the
// concatenated tensor is never materialised. Feature preparation (clamp, demodulation, log1p,
// depth normalisation, replicate padding) and the output 1x1 convolution with decode and
// remodulation are single elementwise kernels.
#include "lumen/gpu/denoise_gpu.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace lumen {
namespace gpu {

namespace {

using namespace nvcuda;

#define LUMEN_DN_CHECK(call)                                                                       \
  do {                                                                                             \
    cudaError_t e_ = (call);                                                                       \
    if (e_ != cudaSuccess)                                                                         \
      throw std::runtime_error(std::string("CUDA denoiser: ") + #call + ": " + cudaGetErrorString(e_)); \
  } while (0)

// Launch errors (bad configuration) surface immediately and name the kernel; no synchronisation.
void check_launch(const char* kernel) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA denoiser: launching ") + kernel + ": " + cudaGetErrorString(e));
}

constexpr int kPad = 32;  // channel padding unit (= the GEMM K tile)
int round_up(int v, int m) { return (v + m - 1) / m * m; }

// Owning device allocation. Move-only: a copy would free the same pointer twice, and the unchecked
// cudaFree error would then surface at some unrelated later cudaGetLastError().
struct DevBuf {
  void* p = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes) {
    o.p = nullptr;
    o.bytes = 0;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      release();
      p = o.p;
      bytes = o.bytes;
      o.p = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  ~DevBuf() { release(); }
  void release() {
    if (p) cudaFree(p);
    p = nullptr;
    bytes = 0;
  }
  void ensure(size_t n) {
    if (n <= bytes) return;
    release();
    LUMEN_DN_CHECK(cudaMalloc(&p, n));
    bytes = n;
  }
  template <typename T>
  T* as() const {
    return static_cast<T*>(p);
  }
};

// ---------------------------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------------------------

struct PrepParams {
  int H, W, Hp, Wp, cpad;
  int use_normal, use_depth, demodulate, log1p_input, depth_normalize;
  float albedo_eps, firefly_clamp;
};

// Largest depth (non-negative floats order like their bit patterns).
__global__ void depth_max_kernel(const float* depth, int n, unsigned int* out) {
  unsigned int m = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    m = max(m, __float_as_uint(fmaxf(depth[i], 0.f)));
  for (int o = 16; o > 0; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, m);
}

// Network input features with replicate padding (same arithmetic as denoise::pixel_features).
__global__ void prep_kernel(const float* beauty, const float* albedo, const float* normal, const float* depth,
                            const unsigned int* depth_max_bits, PrepParams p, __half* x) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= p.Hp * p.Wp) return;
  const int y = idx / p.Wp, xx = idx - y * p.Wp;
  const size_t i = static_cast<size_t>(min(y, p.H - 1)) * p.W + min(xx, p.W - 1);
  float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int c = 0;
  for (int k = 0; k < 3; ++k) {
    float v = fminf(beauty[3 * i + k], p.firefly_clamp);
    if (p.demodulate) v = v / (albedo[3 * i + k] + p.albedo_eps);
    if (p.log1p_input) v = log1pf(fmaxf(v, 0.f));
    f[c++] = v;
  }
  if (p.use_normal)
    for (int k = 0; k < 3; ++k) f[c++] = normal[3 * i + k];
  if (p.use_depth) {
    float d = depth[i];
    if (p.depth_normalize) d = d / fmaxf(__uint_as_float(*depth_max_bits), 1e-6f);
    f[c++] = d;
  }
  __half* out = x + static_cast<size_t>(idx) * p.cpad;
  __align__(16) __half h[8];
  for (int k = 0; k < 8; ++k) h[k] = __float2half_rn(f[k]);
  reinterpret_cast<uint4*>(out)[0] = *reinterpret_cast<const uint4*>(h);
  const uint4 zero = make_uint4(0, 0, 0, 0);
  for (int g = 1; g < p.cpad / 8; ++g) reinterpret_cast<uint4*>(out)[g] = zero;
}

struct ConvArgs {
  const __half* a;   // full-resolution input, NHWC, ca channels
  const __half* b;   // half-resolution input (nearest-upsampled on load), cb channels; null if cb == 0
  int ca, cb;
  int H, W;          // output resolution (= the resolution of `a`)
  const __half* w;   // packed weights [9][ca + cb][cout]
  const float* bias; // [cout]
  __half* out;       // NHWC, cout channels
  int cout;
  float slope;
};

constexpr int kBM = 128, kBK = 32, kThreads = 256;

template <int BN>
struct ConvSmem {
  static constexpr int LDA = kBK + 8, LDB = BN + 8, LDC = BN + 4;
  static constexpr int kAB = (kBM * LDA + kBK * LDB) * 2;
  static constexpr int kC = kBM * LDC * 4;
  static constexpr int kBytes = kAB > kC ? kAB : kC;
};

template <int BN>
__global__ void __launch_bounds__(kThreads) conv3x3_kernel(ConvArgs p) {
  using S = ConvSmem<BN>;
  constexpr int LDA = S::LDA, LDB = S::LDB, LDC = S::LDC;
  constexpr int WARPS_M = 4, WARPS_N = 2;
  constexpr int WM = kBM / WARPS_M, WN = BN / WARPS_N;
  constexpr int FM = WM / 16, FN = WN / 16;
  __shared__ __align__(128) unsigned char smem[S::kBytes];
  __half* As = reinterpret_cast<__half*>(smem);
  __half* Bs = As + kBM * LDA;
  float* Cs = reinterpret_cast<float*>(smem);

  const int tid = threadIdx.x, warp = tid >> 5;
  const int wm = warp % WARPS_M, wn = warp / WARPS_M;
  const int M = p.H * p.W;
  const int m0 = blockIdx.x * kBM, n0 = blockIdx.y * BN;
  const int cin = p.ca + p.cb;
  const int Wh = p.W >> 1;

  // Each thread loads two (pixel, 8-channel group) slots of the A tile per K step.
  int ap[2], aq[2], ay[2], ax[2];
  bool av[2];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    const int idx = tid + s * kThreads;
    ap[s] = idx >> 2;
    aq[s] = idx & 3;
    const int m = m0 + ap[s];
    av[s] = m < M;
    ay[s] = av[s] ? m / p.W : 0;
    ax[s] = av[s] ? m - ay[s] * p.W : 0;
  }

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FM][FN];
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j) wmma::fill_fragment(acc[i][j], 0.f);

  for (int tap = 0; tap < 9; ++tap) {
    const int dy = tap / 3 - 1, dx = tap % 3 - 1;
    for (int c0 = 0; c0 < cin; c0 += kBK) {
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        uint4 v = make_uint4(0, 0, 0, 0);
        const int sy = ay[s] + dy, sx = ax[s] + dx;
        if (av[s] && sy >= 0 && sy < p.H && sx >= 0 && sx < p.W) {
          const __half* src =
              c0 < p.ca ? p.a + (static_cast<size_t>(sy) * p.W + sx) * p.ca + c0 + aq[s] * 8
                        : p.b + (static_cast<size_t>(sy >> 1) * Wh + (sx >> 1)) * p.cb + (c0 - p.ca) + aq[s] * 8;
          v = __ldg(reinterpret_cast<const uint4*>(src));
        }
        *reinterpret_cast<uint4*>(As + ap[s] * LDA + aq[s] * 8) = v;
      }
      for (int idx = tid; idx < kBK * BN / 8; idx += kThreads) {
        const int r = idx / (BN / 8), cc = idx % (BN / 8);
        *reinterpret_cast<uint4*>(Bs + r * LDB + cc * 8) = __ldg(reinterpret_cast<const uint4*>(
            p.w + (static_cast<size_t>(tap) * cin + c0 + r) * p.cout + n0 + cc * 8));
      }
      __syncthreads();
#pragma unroll
      for (int kk = 0; kk < kBK; kk += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[FM];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[FN];
#pragma unroll
        for (int i = 0; i < FM; ++i) wmma::load_matrix_sync(af[i], As + (wm * WM + i * 16) * LDA + kk, LDA);
#pragma unroll
        for (int j = 0; j < FN; ++j) wmma::load_matrix_sync(bf[j], Bs + kk * LDB + wn * WN + j * 16, LDB);
#pragma unroll
        for (int i = 0; i < FM; ++i)
#pragma unroll
          for (int j = 0; j < FN; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
      }
      __syncthreads();
    }
  }

  // Epilogue: accumulators -> shared -> bias + LeakyReLU -> fp16, 8 channels per store.
#pragma unroll
  for (int i = 0; i < FM; ++i)
#pragma unroll
    for (int j = 0; j < FN; ++j)
      wmma::store_matrix_sync(Cs + (wm * WM + i * 16) * LDC + wn * WN + j * 16, acc[i][j], LDC, wmma::mem_row_major);
  __syncthreads();
  for (int idx = tid; idx < kBM * BN / 8; idx += kThreads) {
    const int r = idx / (BN / 8), cc = idx % (BN / 8);
    const int m = m0 + r;
    if (m >= M) continue;
    __align__(16) __half h[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float v = Cs[r * LDC + cc * 8 + e] + p.bias[n0 + cc * 8 + e];
      v = v >= 0.f ? v : v * p.slope;
      h[e] = __float2half_rn(v);
    }
    *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(m) * p.cout + n0 + cc * 8) = *reinterpret_cast<const uint4*>(h);
  }
}

// 2x2 max pooling, NHWC, 8 channels per thread.
__global__ void maxpool_kernel(const __half* in, int H, int W, int C, __half* out) {
  const int Ho = H / 2, Wo = W / 2, groups = C / 8;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Ho * Wo * groups) return;
  const int g = idx % groups, pix = idx / groups;
  const int y = pix / Wo, x = pix - y * Wo;
  const __half* base = in + (static_cast<size_t>(2 * y) * W + 2 * x) * C + g * 8;
  const size_t row = static_cast<size_t>(W) * C;
  __align__(16) __half v[4][8];
  *reinterpret_cast<uint4*>(v[0]) = __ldg(reinterpret_cast<const uint4*>(base));
  *reinterpret_cast<uint4*>(v[1]) = __ldg(reinterpret_cast<const uint4*>(base + C));
  *reinterpret_cast<uint4*>(v[2]) = __ldg(reinterpret_cast<const uint4*>(base + row));
  *reinterpret_cast<uint4*>(v[3]) = __ldg(reinterpret_cast<const uint4*>(base + row + C));
  __align__(16) __half r[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float m = fmaxf(fmaxf(__half2float(v[0][e]), __half2float(v[1][e])),
                          fmaxf(__half2float(v[2][e]), __half2float(v[3][e])));
    r[e] = __float2half_rn(m);
  }
  *reinterpret_cast<uint4*>(out + static_cast<size_t>(pix) * C + g * 8) = *reinterpret_cast<const uint4*>(r);
}

struct OutParams {
  int H, W, Wp, C;
  int demodulate, log1p_input;
  float log_max;
};

// Output 1x1 convolution (C -> 3), decode, remodulation, crop to H x W, fp32 RGB.
__global__ void output_kernel(const __half* in, const float* w, const float* bias, const float* albedo, OutParams p,
                              float* rgb) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= p.H * p.W) return;
  const int y = idx / p.W, x = idx - y * p.W;
  const __half* src = in + (static_cast<size_t>(y) * p.Wp + x) * p.C;
  float acc[3] = {bias[0], bias[1], bias[2]};
  for (int c = 0; c < p.C; c += 8) {
    __align__(16) __half h[8];
    *reinterpret_cast<uint4*>(h) = __ldg(reinterpret_cast<const uint4*>(src + c));
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float v = __half2float(h[e]);
      acc[0] += w[c + e] * v;
      acc[1] += w[p.C + c + e] * v;
      acc[2] += w[2 * p.C + c + e] * v;
    }
  }
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    float v = acc[k];
    if (p.log1p_input) v = expm1f(fminf(v, p.log_max));
    if (p.demodulate) v *= albedo[3 * static_cast<size_t>(idx) + k];
    rgb[3 * static_cast<size_t>(idx) + k] = fmaxf(v, 0.f);
  }
}

// ---------------------------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------------------------

// Where each real input channel of a convolution lands in the padded layout.
struct Segment {
  int real, padded;
};

struct ConvLayer {
  DevBuf w, bias;
  int cin_pad = 0, cout_pad = 0;
};

ConvLayer pack_conv(const denoise::Conv& c, const std::vector<Segment>& in_segments) {
  ConvLayer L;
  L.cout_pad = round_up(c.out, kPad);
  int real_total = 0;
  for (const Segment& s : in_segments) {
    L.cin_pad += s.padded;
    real_total += s.real;
  }
  if (real_total != c.in) throw std::logic_error("CUDA denoiser: channel layout mismatch in " + c.name);
  std::vector<__half> w(static_cast<size_t>(9) * L.cin_pad * L.cout_pad, __float2half(0.f));
  int real_i = 0, pad_base = 0;
  for (const Segment& s : in_segments) {
    for (int k = 0; k < s.real; ++k, ++real_i) {
      const int pi = pad_base + k;
      for (int ky = 0; ky < 3; ++ky)
        for (int kx = 0; kx < 3; ++kx)
          for (int o = 0; o < c.out; ++o)
            w[(static_cast<size_t>(ky * 3 + kx) * L.cin_pad + pi) * L.cout_pad + o] = __float2half(c.w(o, real_i, ky, kx));
    }
    pad_base += s.padded;
  }
  std::vector<float> b(static_cast<size_t>(L.cout_pad), 0.f);
  std::copy(c.bias.begin(), c.bias.end(), b.begin());
  L.w.ensure(w.size() * sizeof(__half));
  L.bias.ensure(b.size() * sizeof(float));
  LUMEN_DN_CHECK(cudaMemcpy(L.w.p, w.data(), w.size() * sizeof(__half), cudaMemcpyHostToDevice));
  LUMEN_DN_CHECK(cudaMemcpy(L.bias.p, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice));
  return L;
}

void launch_conv(const ConvLayer& L, const __half* a, int ca, const __half* b, int cb, int H, int W, __half* out,
                 float slope, cudaStream_t stream) {
  ConvArgs p{a, b, ca, cb, H, W, L.w.as<__half>(), L.bias.as<float>(), out, L.cout_pad, slope};
  const int M = H * W;
  if (L.cout_pad % 64 == 0) {
    dim3 grid((M + kBM - 1) / kBM, L.cout_pad / 64);
    conv3x3_kernel<64><<<grid, kThreads, 0, stream>>>(p);
    check_launch("conv3x3<64>");
  } else {
    dim3 grid((M + kBM - 1) / kBM, L.cout_pad / 32);
    conv3x3_kernel<32><<<grid, kThreads, 0, stream>>>(p);
    check_launch("conv3x3<32>");
  }
}

}  // namespace

struct Denoiser::Impl {
  denoise::Network net;
  std::vector<ConvLayer> layers;  // 3x3 convolutions in execution order
  DevBuf out_w, out_b;            // output 1x1 conv, fp32 [3][C0pad], [3]
  int c0_pad = 0;
  int in_pad = kPad;

  // Frame buffers (resized on demand).
  int H = 0, W = 0, Hp = 0, Wp = 0;
  DevBuf beauty, albedo, normal, depth, depth_max, x, rgb;
  std::vector<DevBuf> skip, tmp, pooled;  // per level
  cudaStream_t stream = nullptr;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;

  explicit Impl(const denoise::Network& n) : net(n) {
    LUMEN_DN_CHECK(cudaStreamCreate(&stream));
    LUMEN_DN_CHECK(cudaEventCreate(&ev0));
    LUMEN_DN_CHECK(cudaEventCreate(&ev1));
    const int F = denoise::feature_count(net);
    in_pad = round_up(F, kPad);
    auto wp = [&](int l) { return round_up(net.width(l), kPad); };
    size_t ci = 0;
    layers.push_back(pack_conv(net.convs[ci++], {{F, in_pad}}));
    layers.push_back(pack_conv(net.convs[ci++], {{net.width(0), wp(0)}}));
    for (int l = 0; l < net.depth - 1; ++l) {
      layers.push_back(pack_conv(net.convs[ci++], {{net.width(l), wp(l)}}));
      layers.push_back(pack_conv(net.convs[ci++], {{net.width(l + 1), wp(l + 1)}}));
    }
    for (int l = net.depth - 2; l >= 0; --l) {
      layers.push_back(pack_conv(net.convs[ci++], {{net.width(l), wp(l)}, {net.width(l + 1), wp(l + 1)}}));
      layers.push_back(pack_conv(net.convs[ci++], {{net.width(l), wp(l)}}));
    }
    const denoise::Conv& oc = net.convs[ci];
    c0_pad = wp(0);
    std::vector<float> w(static_cast<size_t>(3) * c0_pad, 0.f);
    for (int o = 0; o < 3; ++o)
      for (int i = 0; i < oc.in; ++i) w[static_cast<size_t>(o) * c0_pad + i] = oc.w(o, i, 0, 0);
    out_w.ensure(w.size() * sizeof(float));
    out_b.ensure(3 * sizeof(float));
    LUMEN_DN_CHECK(cudaMemcpy(out_w.p, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    LUMEN_DN_CHECK(cudaMemcpy(out_b.p, oc.bias.data(), 3 * sizeof(float), cudaMemcpyHostToDevice));
    skip.resize(static_cast<size_t>(net.depth));
    tmp.resize(static_cast<size_t>(net.depth));
    pooled.resize(static_cast<size_t>(net.depth));
  }

  ~Impl() {
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    if (stream) cudaStreamDestroy(stream);
  }

  void resize(int h, int w) {
    H = h;
    W = w;
    const int s = net.stride();
    Hp = (H + s - 1) / s * s;
    Wp = (W + s - 1) / s * s;
    const size_t n = static_cast<size_t>(H) * W;
    beauty.ensure(3 * n * 4);
    albedo.ensure(3 * n * 4);
    normal.ensure(3 * n * 4);
    depth.ensure(n * 4);
    rgb.ensure(3 * n * 4);
    depth_max.ensure(4);
    x.ensure(static_cast<size_t>(Hp) * Wp * in_pad * 2);
    for (int l = 0; l < net.depth; ++l) {
      const size_t px = static_cast<size_t>(Hp >> l) * (Wp >> l);
      const size_t c = static_cast<size_t>(round_up(net.width(l), kPad));
      skip[l].ensure(px * c * 2);
      tmp[l].ensure(px * c * 2);
      if (l > 0) pooled[l].ensure(px * round_up(net.width(l - 1), kPad) * 2);
    }
  }

  size_t held_bytes() const {
    size_t b = beauty.bytes + albedo.bytes + normal.bytes + depth.bytes + rgb.bytes + depth_max.bytes + x.bytes +
               out_w.bytes + out_b.bytes;
    for (const ConvLayer& L : layers) b += L.w.bytes + L.bias.bytes;
    for (int l = 0; l < net.depth; ++l) b += skip[l].bytes + tmp[l].bytes + pooled[l].bytes;
    return b;
  }

  void run() {
    const float slope = net.leaky_slope;
    auto wp = [&](int l) { return round_up(net.width(l), kPad); };
    // Features.
    LUMEN_DN_CHECK(cudaMemsetAsync(depth_max.p, 0, 4, stream));
    const int n = H * W;
    if (net.depth_normalize) depth_max_kernel<<<std::min((n + 255) / 256, 1024), 256, 0, stream>>>(
        depth.as<float>(), n, depth_max.as<unsigned int>());
    check_launch("depth_max");
    PrepParams pp{H, W, Hp, Wp, in_pad, net.use_normal, net.use_depth, net.demodulate, net.log1p_input,
                  net.depth_normalize, net.albedo_eps, net.firefly_clamp};
    prep_kernel<<<(Hp * Wp + 255) / 256, 256, 0, stream>>>(beauty.as<float>(), albedo.as<float>(), normal.as<float>(),
                                                          depth.as<float>(), depth_max.as<unsigned int>(), pp,
                                                          x.as<__half>());
    check_launch("prep");
    // Encoder.
    size_t li = 0;
    launch_conv(layers[li++], x.as<__half>(), in_pad, nullptr, 0, Hp, Wp, tmp[0].as<__half>(), slope, stream);
    launch_conv(layers[li++], tmp[0].as<__half>(), wp(0), nullptr, 0, Hp, Wp, skip[0].as<__half>(), slope, stream);
    for (int l = 1; l < net.depth; ++l) {
      const int h = Hp >> l, w = Wp >> l, cprev = wp(l - 1);
      const int total = h * w * (cprev / 8);
      maxpool_kernel<<<(total + 255) / 256, 256, 0, stream>>>(skip[l - 1].as<__half>(), h * 2, w * 2, cprev,
                                                              pooled[l].as<__half>());
      check_launch("maxpool");
      launch_conv(layers[li++], pooled[l].as<__half>(), cprev, nullptr, 0, h, w, tmp[l].as<__half>(), slope, stream);
      launch_conv(layers[li++], tmp[l].as<__half>(), wp(l), nullptr, 0, h, w, skip[l].as<__half>(), slope, stream);
    }
    // Decoder: conv a reads [skip_l, upsample(cur)]; conv b writes back into skip_l (consumed).
    for (int l = net.depth - 2; l >= 0; --l) {
      const int h = Hp >> l, w = Wp >> l;
      launch_conv(layers[li++], skip[l].as<__half>(), wp(l), skip[l + 1].as<__half>(), wp(l + 1), h, w,
                  tmp[l].as<__half>(), slope, stream);
      launch_conv(layers[li++], tmp[l].as<__half>(), wp(l), nullptr, 0, h, w, skip[l].as<__half>(), slope, stream);
    }
    OutParams op{H, W, Wp, c0_pad, net.demodulate, net.log1p_input, denoise::kLogOutputMax};
    output_kernel<<<(n + 255) / 256, 256, 0, stream>>>(skip[0].as<__half>(), out_w.as<float>(), out_b.as<float>(),
                                                      albedo.as<float>(), op, rgb.as<float>());
    check_launch("output");
  }

  double timed_run() {
    LUMEN_DN_CHECK(cudaEventRecord(ev0, stream));
    run();
    LUMEN_DN_CHECK(cudaEventRecord(ev1, stream));
    LUMEN_DN_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    LUMEN_DN_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms;
  }
};

Denoiser::Denoiser(const denoise::Network& net) : impl_(new Impl(net)) {}
Denoiser::~Denoiser() = default;

const denoise::Network& Denoiser::network() const { return impl_->net; }

denoise::DenoiseStats Denoiser::denoise(const Framebuffer& in, std::vector<float>& out_rgb) {
  Impl& m = *impl_;
  if (in.width <= 0 || in.height <= 0) throw std::invalid_argument("CUDA denoiser: empty frame");
  const size_t n = in.pixel_count();
  if (in.beauty.size() != 3 * n || in.albedo.size() != 3 * n || in.normal.size() != 3 * n || in.depth.size() != n)
    throw std::invalid_argument("CUDA denoiser: the frame needs beauty, albedo, normal and depth buffers");
  if (in.width != m.W || in.height != m.H) m.resize(in.height, in.width);
  LUMEN_DN_CHECK(cudaMemcpyAsync(m.beauty.p, in.beauty.data(), 3 * n * 4, cudaMemcpyHostToDevice, m.stream));
  LUMEN_DN_CHECK(cudaMemcpyAsync(m.albedo.p, in.albedo.data(), 3 * n * 4, cudaMemcpyHostToDevice, m.stream));
  LUMEN_DN_CHECK(cudaMemcpyAsync(m.normal.p, in.normal.data(), 3 * n * 4, cudaMemcpyHostToDevice, m.stream));
  LUMEN_DN_CHECK(cudaMemcpyAsync(m.depth.p, in.depth.data(), n * 4, cudaMemcpyHostToDevice, m.stream));
  denoise::DenoiseStats st;
  st.milliseconds = m.timed_run();
  out_rgb.resize(3 * n);
  LUMEN_DN_CHECK(cudaMemcpyAsync(out_rgb.data(), m.rgb.p, 3 * n * 4, cudaMemcpyDeviceToHost, m.stream));
  LUMEN_DN_CHECK(cudaStreamSynchronize(m.stream));
  st.peak_bytes = m.held_bytes();
  return st;
}

std::vector<double> Denoiser::benchmark(int warmup, int repeats) {
  Impl& m = *impl_;
  if (m.H == 0) throw std::logic_error("CUDA denoiser: benchmark() needs a frame from denoise() first");
  for (int i = 0; i < warmup; ++i) m.timed_run();
  std::vector<double> ms;
  for (int i = 0; i < repeats; ++i) ms.push_back(m.timed_run());
  return ms;
}

}  // namespace gpu
}  // namespace lumen
