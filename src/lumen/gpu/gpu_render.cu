// CUDA back end: one thread per pixel, the shared integrator per sample.
#include "lumen/gpu/gpu_render.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "lumen/core/integrator.h"

namespace lumen {
namespace gpu {

namespace {

void check(cudaError_t err, const char* what, const char* file, int line) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error in ") + what + " (" + file + ":" + std::to_string(line) +
                             "): " + cudaGetErrorString(err));
}
#define LUMEN_CUDA_CHECK(call) check((call), #call, __FILE__, __LINE__)

// Owning device allocation.
template <typename T>
class DeviceArray {
 public:
  DeviceArray() = default;
  ~DeviceArray() { reset(); }
  DeviceArray(const DeviceArray&) = delete;
  DeviceArray& operator=(const DeviceArray&) = delete;

  void allocate(size_t n) {
    if (n == count_) return;
    reset();
    if (n == 0) return;
    LUMEN_CUDA_CHECK(cudaMalloc(&ptr_, n * sizeof(T)));
    count_ = n;
  }
  void upload(const std::vector<T>& v) {
    allocate(v.size());
    if (!v.empty()) LUMEN_CUDA_CHECK(cudaMemcpy(ptr_, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* dst, size_t n) const {
    if (n) LUMEN_CUDA_CHECK(cudaMemcpy(dst, ptr_, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
  void zero() {
    if (count_) LUMEN_CUDA_CHECK(cudaMemset(ptr_, 0, count_ * sizeof(T)));
  }
  void reset() {
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
    count_ = 0;
  }
  T* get() const { return ptr_; }
  size_t size() const { return count_; }
  size_t bytes() const { return count_ * sizeof(T); }

 private:
  T* ptr_ = nullptr;
  size_t count_ = 0;
};

// Accumulation buffers. Samples are added to the running sums in sample
// order, exactly like the host renderer, so splitting a render into several
// launches does not change the result.
struct Accum {
  float* beauty;  // 3 floats per pixel
  float* albedo;
  float* normal;
  float* depth;   // 1 float per pixel
};

__global__ void render_kernel(SceneView scene, RenderSettings s, uint32_t first, uint32_t count, Accum acc,
                              unsigned long long* ray_counter) {
  const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= s.width || py >= s.height) return;
  const size_t i = static_cast<size_t>(py) * s.width + px;

  Vec3 sum(acc.beauty[3 * i], acc.beauty[3 * i + 1], acc.beauty[3 * i + 2]);
  Vec3 albedo(acc.albedo[3 * i], acc.albedo[3 * i + 1], acc.albedo[3 * i + 2]);
  Vec3 normal(acc.normal[3 * i], acc.normal[3 * i + 1], acc.normal[3 * i + 2]);
  float depth = acc.depth[i];
  uint32_t rays = 0;
  for (uint32_t k = first; k < first + count; ++k) {
    Aov aov;
    const PathResult r = trace_path(scene, s, px, py, s.sample_offset + k, &aov);
    sum += r.radiance;
    albedo += aov.albedo;
    normal += aov.normal;
    depth += aov.depth;
    rays += r.rays;
  }
  acc.beauty[3 * i] = sum.x;
  acc.beauty[3 * i + 1] = sum.y;
  acc.beauty[3 * i + 2] = sum.z;
  acc.albedo[3 * i] = albedo.x;
  acc.albedo[3 * i + 1] = albedo.y;
  acc.albedo[3 * i + 2] = albedo.z;
  acc.normal[3 * i] = normal.x;
  acc.normal[3 * i + 1] = normal.y;
  acc.normal[3 * i + 2] = normal.z;
  acc.depth[i] = depth;
  atomicAdd(ray_counter, static_cast<unsigned long long>(rays));
}

__global__ void aov_kernel(SceneView scene, RenderSettings s, uint32_t first, uint32_t count, Accum acc) {
  const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= s.width || py >= s.height) return;
  const size_t i = static_cast<size_t>(py) * s.width + px;
  Vec3 albedo(acc.albedo[3 * i], acc.albedo[3 * i + 1], acc.albedo[3 * i + 2]);
  Vec3 normal(acc.normal[3 * i], acc.normal[3 * i + 1], acc.normal[3 * i + 2]);
  float depth = acc.depth[i];
  for (uint32_t k = first; k < first + count; ++k) {
    const Aov aov = trace_aov(scene, s, px, py, s.sample_offset + k);
    albedo += aov.albedo;
    normal += aov.normal;
    depth += aov.depth;
  }
  acc.albedo[3 * i] = albedo.x;
  acc.albedo[3 * i + 1] = albedo.y;
  acc.albedo[3 * i + 2] = albedo.z;
  acc.normal[3 * i] = normal.x;
  acc.normal[3 * i + 1] = normal.y;
  acc.normal[3 * i + 2] = normal.z;
  acc.depth[i] = depth;
}

__global__ void debug_kernel(SceneView scene, RenderSettings s, uint32_t px, uint32_t py, uint32_t sample,
                             PathDebug* debug, PathResult* result) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  Aov aov;
  *result = trace_path(scene, s, px, py, sample, &aov, debug);
}

__global__ void query_kernel(SceneView scene, const Ray* rays, uint32_t n, uint32_t* ids, float* ts) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float tmax = kInfinity;
  uint32_t best = kInvalidIndex;
  if (scene.num_triangles > 0 && closest_triangle(scene, rays[i], 0.f, tmax, best)) {
    ids[i] = triangle_id(scene, best);
    ts[i] = tmax;
  } else {
    ids[i] = kInvalidIndex;
    ts[i] = 0.f;
  }
}

size_t device_bytes_in_use() {
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return total_b - free_b;
}

}  // namespace

bool available() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

DeviceInfo device_info() {
  DeviceInfo info;
  int dev = 0;
  LUMEN_CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  LUMEN_CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  info.name = p.name;
  info.sm_major = p.major;
  info.sm_minor = p.minor;
  info.multiprocessors = p.multiProcessorCount;
  info.total_bytes = p.totalGlobalMem;
  cudaDriverGetVersion(&info.driver_version);
  cudaRuntimeGetVersion(&info.runtime_version);
  return info;
}

struct GpuRenderer::Impl {
  GpuOptions options;
  SceneView view;  // pointers into the device arrays below
  DeviceArray<Sphere> spheres;
  DeviceArray<Plane> planes;
  DeviceArray<Triangle> triangles;
  DeviceArray<QuadLight> lights;
  DeviceArray<Material> materials;
  DeviceArray<BvhNode> bvh_nodes;
  DeviceArray<uint32_t> triangle_ids;
  uint32_t num_bvh_nodes = 0;
  DeviceArray<float> beauty, albedo, normal, depth;
  DeviceArray<unsigned long long> rays;
  cudaEvent_t start = nullptr, stop = nullptr;
  size_t peak_used = 0;

  void ensure_buffers(size_t pixels) {
    beauty.allocate(3 * pixels);
    albedo.allocate(3 * pixels);
    normal.allocate(3 * pixels);
    depth.allocate(pixels);
    rays.allocate(1);
  }

  uint32_t samples_per_launch(const RenderSettings& s) const {
    // About 4M paths per launch keeps each kernel well under ~100 ms at the
    // throughputs we expect, far below the 2 s watchdog.
    const uint64_t budget = options.max_paths_per_launch ? options.max_paths_per_launch : (uint64_t(1) << 22);
    const uint64_t pixels = uint64_t(s.width) * s.height;
    return static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(s.spp, budget / std::max<uint64_t>(1, pixels))));
  }

  template <typename Launch>
  RenderStats run(const RenderSettings& s, Framebuffer& out, bool aov_only, Launch launch) {
    if (s.width == 0 || s.height == 0 || s.spp == 0) throw std::runtime_error("empty render request");
    const size_t pixels = size_t(s.width) * s.height;
    ensure_buffers(pixels);
    beauty.zero();
    albedo.zero();
    normal.zero();
    depth.zero();
    rays.zero();
    const Accum acc{beauty.get(), albedo.get(), normal.get(), depth.get()};
    const dim3 block(options.block_x, options.block_y);
    const dim3 grid((s.width + block.x - 1) / block.x, (s.height + block.y - 1) / block.y);
    const uint32_t chunk = samples_per_launch(s);

    LUMEN_CUDA_CHECK(cudaEventRecord(start));
    for (uint32_t first = 0; first < s.spp; first += chunk) {
      const uint32_t count = std::min(chunk, s.spp - first);
      launch(grid, block, first, count, acc);
      LUMEN_CUDA_CHECK(cudaGetLastError());
    }
    LUMEN_CUDA_CHECK(cudaEventRecord(stop));
    LUMEN_CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    LUMEN_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    peak_used = std::max(peak_used, device_bytes_in_use());

    RenderStats st;
    st.milliseconds = ms;
    out.resize(static_cast<int>(s.width), static_cast<int>(s.height));
    if (!aov_only) {
      unsigned long long r = 0;
      rays.download(&r, 1);
      st.rays = r;
      beauty.download(out.beauty.data(), 3 * pixels);
    } else {
      st.rays = uint64_t(pixels) * s.spp;
    }
    albedo.download(out.albedo.data(), 3 * pixels);
    normal.download(out.normal.data(), 3 * pixels);
    depth.download(out.depth.data(), pixels);
    // Same normalization as the host renderer: sum * (1 / spp) in float.
    const float inv = 1.f / static_cast<float>(s.spp);
    for (float& v : out.beauty) v *= inv;
    for (float& v : out.albedo) v *= inv;
    for (float& v : out.normal) v *= inv;
    for (float& v : out.depth) v *= inv;
    return st;
  }
};

GpuRenderer::GpuRenderer(const Scene& scene, const GpuOptions& options) : impl_(new Impl) {
  impl_->options = options;
  impl_->spheres.upload(scene.spheres);
  impl_->planes.upload(scene.planes);
  impl_->triangles.upload(scene.triangles);
  impl_->lights.upload(scene.lights);
  impl_->materials.upload(scene.materials);
  impl_->bvh_nodes.upload(scene.bvh_nodes);
  impl_->triangle_ids.upload(scene.triangle_ids);
  impl_->num_bvh_nodes = static_cast<uint32_t>(scene.bvh_nodes.size());
  SceneView v = scene.view();
  v.spheres = impl_->spheres.get();
  v.planes = impl_->planes.get();
  v.triangles = impl_->triangles.get();
  v.lights = impl_->lights.get();
  v.materials = impl_->materials.get();
  v.bvh_nodes = impl_->bvh_nodes.get();
  v.triangle_ids = impl_->triangle_ids.get();
  v.num_bvh_nodes = options.use_bvh ? impl_->num_bvh_nodes : 0;
  impl_->view = v;
  LUMEN_CUDA_CHECK(cudaEventCreate(&impl_->start));
  LUMEN_CUDA_CHECK(cudaEventCreate(&impl_->stop));
  impl_->peak_used = device_bytes_in_use();
}

GpuRenderer::~GpuRenderer() {
  if (impl_->start) cudaEventDestroy(impl_->start);
  if (impl_->stop) cudaEventDestroy(impl_->stop);
}

RenderStats GpuRenderer::render(const RenderSettings& s, Framebuffer& out) {
  Impl& im = *impl_;
  return im.run(s, out, false, [&](dim3 grid, dim3 block, uint32_t first, uint32_t count, const Accum& acc) {
    render_kernel<<<grid, block>>>(im.view, s, first, count, acc, im.rays.get());
  });
}

RenderStats GpuRenderer::render_aov(const RenderSettings& s, Framebuffer& out) {
  Impl& im = *impl_;
  return im.run(s, out, true, [&](dim3 grid, dim3 block, uint32_t first, uint32_t count, const Accum& acc) {
    aov_kernel<<<grid, block>>>(im.view, s, first, count, acc);
  });
}

PathResult GpuRenderer::debug_path(const RenderSettings& s, uint32_t px, uint32_t py, uint32_t sample, PathDebug& out) {
  DeviceArray<PathDebug> d_debug;
  DeviceArray<PathResult> d_result;
  d_debug.allocate(1);
  d_result.allocate(1);
  d_debug.zero();
  debug_kernel<<<1, 1>>>(impl_->view, s, px, py, sample, d_debug.get(), d_result.get());
  LUMEN_CUDA_CHECK(cudaGetLastError());
  LUMEN_CUDA_CHECK(cudaDeviceSynchronize());
  PathResult r;
  d_debug.download(&out, 1);
  d_result.download(&r, 1);
  return r;
}

double GpuRenderer::query_triangles(const std::vector<Ray>& rays, std::vector<uint32_t>& hit_ids,
                                    std::vector<float>& hit_t) {
  const uint32_t n = static_cast<uint32_t>(rays.size());
  hit_ids.assign(n, kInvalidIndex);
  hit_t.assign(n, 0.f);
  if (n == 0) return 0.0;
  DeviceArray<Ray> d_rays;
  DeviceArray<uint32_t> d_ids;
  DeviceArray<float> d_t;
  d_rays.upload(rays);
  d_ids.allocate(n);
  d_t.allocate(n);
  LUMEN_CUDA_CHECK(cudaEventRecord(impl_->start));
  query_kernel<<<(n + 127) / 128, 128>>>(impl_->view, d_rays.get(), n, d_ids.get(), d_t.get());
  LUMEN_CUDA_CHECK(cudaGetLastError());
  LUMEN_CUDA_CHECK(cudaEventRecord(impl_->stop));
  LUMEN_CUDA_CHECK(cudaEventSynchronize(impl_->stop));
  float ms = 0.f;
  LUMEN_CUDA_CHECK(cudaEventElapsedTime(&ms, impl_->start, impl_->stop));
  d_ids.download(hit_ids.data(), n);
  d_t.download(hit_t.data(), n);
  return ms;
}

size_t GpuRenderer::scene_bytes() const {
  return impl_->spheres.bytes() + impl_->planes.bytes() + impl_->triangles.bytes() + impl_->lights.bytes() +
         impl_->materials.bytes() + impl_->bvh_nodes.bytes() + impl_->triangle_ids.bytes();
}

size_t GpuRenderer::buffer_bytes() const {
  return impl_->beauty.bytes() + impl_->albedo.bytes() + impl_->normal.bytes() + impl_->depth.bytes() +
         impl_->rays.bytes();
}

size_t GpuRenderer::peak_device_bytes_used() const { return impl_->peak_used; }

void GpuRenderer::set_camera(const Camera& camera) { impl_->view.camera = camera; }

const GpuOptions& GpuRenderer::options() const { return impl_->options; }
void GpuRenderer::set_options(const GpuOptions& options) {
  impl_->options = options;
  impl_->view.num_bvh_nodes = options.use_bvh ? impl_->num_bvh_nodes : 0;
}

}  // namespace gpu
}  // namespace lumen
