// CUDA back end (FR-4). Plain C++ interface: callers need no CUDA headers.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "lumen/core/integrator.h"
#include "lumen/render/framebuffer.h"
#include "lumen/scene/scene.h"

namespace lumen {
namespace gpu {

struct DeviceInfo {
  std::string name;
  int sm_major = 0;
  int sm_minor = 0;
  int multiprocessors = 0;
  size_t total_bytes = 0;
  int driver_version = 0;   // e.g. 13050 for CUDA 13.5
  int runtime_version = 0;
};

// True if a CUDA device is present and usable.
bool available();
DeviceInfo device_info();

// Static properties of the compiled path-tracing kernel (#27).
struct KernelInfo {
  int registers = 0;          // per thread
  size_t local_bytes = 0;     // per thread (stack arrays and register spills)
  int max_threads_per_block = 0;
  int suggested_block = 0;    // cudaOccupancyMaxPotentialBlockSize
  int min_grid = 0;
  int max_active_blocks_per_sm = 0;  // at the current block size
  float occupancy = 0.f;      // active warps / max warps per SM at the current block size
};

enum class Kernel {
  kTuned,   // read-only vector loads, 64-register cap; blocks of at most 128 threads (#27)
  kSimple,  // plain loads, no register cap: the reference kernel (PDD R2)
};

struct GpuOptions {
  Kernel kernel = Kernel::kTuned;
  int block_x = 16;  // threads per block = block_x * block_y (at most 128 for the tuned kernel)
  int block_y = 8;
  // Upper bound on path samples per kernel launch. Long renders are split
  // into several launches so no single kernel trips the OS watchdog (TDR on
  // Windows, about 2 s). 0 = automatic.
  uint64_t max_paths_per_launch = 0;
  bool use_bvh = true;  // false: brute-force triangle intersection (E4 reference)
  // false: render() copies back only the beauty buffer and leaves the AOV buffers of its output empty
  // (the live viewer renders its guides separately with render_aov). render_aov() always copies them.
  bool download_aovs = true;
};

class GpuRenderer {
 public:
  // Uploads the scene once; renders can then be issued repeatedly.
  explicit GpuRenderer(const Scene& scene, const GpuOptions& options = {});
  ~GpuRenderer();
  GpuRenderer(const GpuRenderer&) = delete;
  GpuRenderer& operator=(const GpuRenderer&) = delete;

  // Beauty (mean of s.spp samples) plus AOVs averaged over the same samples.
  // milliseconds = GPU kernel time (CUDA events), excluding uploads and copies.
  RenderStats render(const RenderSettings& s, Framebuffer& out);

  // AOVs only (first hits, no shading).
  RenderStats render_aov(const RenderSettings& s, Framebuffer& out);

  // Traces a single path on the device and records its vertices (PoC E2 bisecting).
  PathResult debug_path(const RenderSettings& s, uint32_t px, uint32_t py, uint32_t sample, PathDebug& out);

  // Closest triangle for each ray (PoC E4). hit_ids receive authoring-order
  // triangle ids (kInvalidIndex for a miss), hit_t the distances.
  // Returns kernel milliseconds (CUDA events).
  double query_triangles(const std::vector<Ray>& rays, std::vector<uint32_t>& hit_ids, std::vector<float>& hit_t);

  // Device memory held by the scene and by the frame buffers.
  size_t scene_bytes() const;
  size_t buffer_bytes() const;
  // Peak device memory in use on the whole device seen during renders (NFR-2).
  size_t peak_device_bytes_used() const;

  // Register, local memory and occupancy figures for the render kernel.
  KernelInfo kernel_info() const;

  // Moves the camera without re-uploading the scene (dataset camera paths).
  void set_camera(const Camera& camera);

  const GpuOptions& options() const;
  void set_options(const GpuOptions& options);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gpu
}  // namespace lumen
