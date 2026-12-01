// CPU emulation of the small slice of the CUDA runtime that Lumen's GPU back
// end uses. It exists so the real kernel and host code (gpu_render.cu,
// kernels.cuh, test_core_cuda.cu) can be compiled by an ordinary C++ compiler
// and run on machines without a GPU, e.g. CI. See README.md in this folder.
//
// This is a checking tool, not a back end: every "device" call runs on host
// threads and the reported device name says so. Timings from it are never
// GPU timings.
//
// What it models: kernel launches (grid/block/thread indices; blocks run
// concurrently on host threads, threads of a block run one after another),
// device memory (malloc/memcpy/memset/free with 256-byte alignment and a
// usage counter), events, the error state, device properties and occupancy
// queries (fixed, plausible numbers), and atomicAdd.
//
// What it does not model: warps, __syncthreads, shared memory, texture/L1
// behaviour, FMA contraction, fast-math, register allocation, the __CUDA_ARCH__
// code paths. Anything in those areas needs a real device.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#include <malloc.h>
#endif

#define LUMEN_CUDA_EMULATION 1

// Function and variable qualifiers: everything is host code here.
#define __global__
#define __host__
#define __device__
#if defined(_MSC_VER)
#define __forceinline__ __forceinline
#else
#define __forceinline__ inline __attribute__((always_inline))
#endif
#define __launch_bounds__(...)

struct uint3 {
  unsigned int x = 0, y = 0, z = 0;
};

struct dim3 {
  unsigned int x = 1, y = 1, z = 1;
  dim3() = default;
  dim3(unsigned int x_, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};

namespace lumen_emu {
// Per-thread launch coordinates; kernels read them like CUDA's built-ins.
inline thread_local uint3 g_thread_idx;
inline thread_local uint3 g_block_idx;
inline thread_local dim3 g_block_dim;
inline thread_local dim3 g_grid_dim;
}  // namespace lumen_emu

#define threadIdx (::lumen_emu::g_thread_idx)
#define blockIdx (::lumen_emu::g_block_idx)
#define blockDim (::lumen_emu::g_block_dim)
#define gridDim (::lumen_emu::g_grid_dim)

typedef enum cudaError {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInvalidConfiguration = 9,
  cudaErrorInvalidDevice = 101,
} cudaError_t;

enum cudaMemcpyKind {
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
};

struct CUevent_st {
  std::chrono::steady_clock::time_point t;
};
typedef CUevent_st* cudaEvent_t;

struct cudaDeviceProp {
  char name[256];
  size_t totalGlobalMem;
  int major;
  int minor;
  int multiProcessorCount;
  int maxThreadsPerMultiProcessor;
  int maxThreadsPerBlock;
};

struct cudaFuncAttributes {
  int numRegs;
  size_t localSizeBytes;
  int maxThreadsPerBlock;
};

namespace lumen_emu {

constexpr size_t kTotalMemory = size_t(8) << 30;  // reported size of the pretend device
constexpr int kMaxThreadsPerSm = 1536;
constexpr int kMaxBlocksPerSm = 24;

struct State {
  std::mutex mutex;
  cudaError_t last_error = cudaSuccess;
  size_t used_bytes = 0;
  std::vector<std::pair<void*, size_t>> allocations;
};
inline State& state() {
  static State s;
  return s;
}

inline cudaError_t set_error(cudaError_t e) {
  if (e != cudaSuccess) {
    std::lock_guard<std::mutex> lock(state().mutex);
    state().last_error = e;
  }
  return e;
}

inline unsigned int worker_count() {
  if (const char* env = std::getenv("LUMEN_EMU_THREADS")) {
    const int n = std::atoi(env);
    if (n > 0) return static_cast<unsigned int>(n);
  }
  return std::max(1u, std::thread::hardware_concurrency());
}

// <<<grid, block>>> replacement. The CMake rewrite turns
//   kernel<<<G, B>>>(args...)  into  launch_cfg(G, B).run(kernel, args...).
struct launch_cfg {
  dim3 grid, block;
  launch_cfg(dim3 g, dim3 b) : grid(g), block(b) {}

  template <typename F, typename... Args>
  void run(F kernel, Args&&... args) const {
    const unsigned int nblocks = grid.x * grid.y * grid.z;
    const unsigned int threads = block.x * block.y * block.z;
    if (nblocks == 0 || threads == 0 || threads > 1024) {
      set_error(cudaErrorInvalidConfiguration);
      return;
    }
    std::atomic<unsigned int> next{0};
    auto worker = [&]() {
      g_grid_dim = grid;
      g_block_dim = block;
      for (unsigned int b = next.fetch_add(1); b < nblocks; b = next.fetch_add(1)) {
        g_block_idx.x = b % grid.x;
        g_block_idx.y = (b / grid.x) % grid.y;
        g_block_idx.z = b / (grid.x * grid.y);
        for (unsigned int t = 0; t < threads; ++t) {
          g_thread_idx.x = t % block.x;
          g_thread_idx.y = (t / block.x) % block.y;
          g_thread_idx.z = t / (block.x * block.y);
          kernel(args...);
        }
      }
    };
    const unsigned int n = std::min(worker_count(), nblocks);
    if (n <= 1) {
      worker();
      return;
    }
    std::vector<std::thread> pool;
    pool.reserve(n - 1);
    for (unsigned int i = 1; i < n; ++i) pool.emplace_back(worker);
    worker();
    for (std::thread& t : pool) t.join();
  }
};

}  // namespace lumen_emu

inline const char* cudaGetErrorString(cudaError_t e) {
  switch (e) {
    case cudaSuccess: return "no error";
    case cudaErrorInvalidValue: return "invalid argument";
    case cudaErrorMemoryAllocation: return "out of memory";
    case cudaErrorInvalidConfiguration: return "invalid configuration argument";
    case cudaErrorInvalidDevice: return "invalid device ordinal";
  }
  return "unknown error";
}

inline cudaError_t cudaGetLastError() {
  std::lock_guard<std::mutex> lock(lumen_emu::state().mutex);
  const cudaError_t e = lumen_emu::state().last_error;
  lumen_emu::state().last_error = cudaSuccess;
  return e;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }  // launches are synchronous here

inline cudaError_t cudaGetDeviceCount(int* n) {
  *n = 1;
  return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* dev) {
  *dev = 0;
  return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int dev) {
  if (dev != 0) return lumen_emu::set_error(cudaErrorInvalidDevice);
  std::memset(p, 0, sizeof(*p));
  std::strncpy(p->name, "Lumen CUDA emulation (host CPU threads, NOT a GPU)", sizeof(p->name) - 1);
  p->totalGlobalMem = lumen_emu::kTotalMemory;
  p->major = 8;
  p->minor = 9;
  p->multiProcessorCount = static_cast<int>(lumen_emu::worker_count());
  p->maxThreadsPerMultiProcessor = lumen_emu::kMaxThreadsPerSm;
  p->maxThreadsPerBlock = 1024;
  return cudaSuccess;
}
inline cudaError_t cudaDriverGetVersion(int* v) {
  *v = 0;
  return cudaSuccess;
}
inline cudaError_t cudaRuntimeGetVersion(int* v) {
  *v = 0;
  return cudaSuccess;
}

inline cudaError_t cudaMalloc(void** ptr, size_t bytes) {
  using lumen_emu::state;
  void* p = nullptr;
  {
    std::lock_guard<std::mutex> lock(state().mutex);
    if (state().used_bytes + bytes > lumen_emu::kTotalMemory) {
      state().last_error = cudaErrorMemoryAllocation;
      *ptr = nullptr;
      return cudaErrorMemoryAllocation;
    }
#if defined(_MSC_VER)
    p = _aligned_malloc((std::max<size_t>(bytes, 1) + 255) / 256 * 256, 256);
#else
    p = std::aligned_alloc(256, (std::max<size_t>(bytes, 1) + 255) / 256 * 256);
#endif
    if (!p) {
      state().last_error = cudaErrorMemoryAllocation;
      *ptr = nullptr;
      return cudaErrorMemoryAllocation;
    }
    state().used_bytes += bytes;
    state().allocations.emplace_back(p, bytes);
  }
  *ptr = p;
  return cudaSuccess;
}
template <typename T>
inline cudaError_t cudaMalloc(T** ptr, size_t bytes) {
  return cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
}

inline cudaError_t cudaFree(void* ptr) {
  using lumen_emu::state;
  if (!ptr) return cudaSuccess;
  std::lock_guard<std::mutex> lock(state().mutex);
  auto& a = state().allocations;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].first == ptr) {
      state().used_bytes -= a[i].second;
      a[i] = a.back();
      a.pop_back();
#if defined(_MSC_VER)
      _aligned_free(ptr);
#else
      std::free(ptr);
#endif
      return cudaSuccess;
    }
  }
  state().last_error = cudaErrorInvalidValue;  // not a device pointer (or freed twice)
  return cudaErrorInvalidValue;
}

inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
  if (bytes) std::memcpy(dst, src, bytes);
  return cudaSuccess;
}
inline cudaError_t cudaMemset(void* ptr, int value, size_t bytes) {
  if (bytes) std::memset(ptr, value, bytes);
  return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
  std::lock_guard<std::mutex> lock(lumen_emu::state().mutex);
  *total_b = lumen_emu::kTotalMemory;
  *free_b = lumen_emu::kTotalMemory - lumen_emu::state().used_bytes;
  return cudaSuccess;
}

inline cudaError_t cudaEventCreate(cudaEvent_t* e) {
  *e = new CUevent_st();
  return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
  delete e;
  return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e) {
  e->t = std::chrono::steady_clock::now();
  return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t a, cudaEvent_t b) {
  *ms = std::chrono::duration<float, std::milli>(b->t - a->t).count();
  return cudaSuccess;
}

// Static kernel properties. Registers are not modelled (0), so the figures the
// register/occupancy report prints under emulation are placeholders.
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* a, const void*) {
  a->numRegs = 0;
  a->localSizeBytes = 0;
  a->maxThreadsPerBlock = 1024;
  return cudaSuccess;
}
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* blocks, const void*, int block_size, size_t) {
  *blocks = std::min(lumen_emu::kMaxBlocksPerSm, lumen_emu::kMaxThreadsPerSm / std::max(1, block_size));
  return cudaSuccess;
}

// Device atomics on host memory.
#if defined(_MSC_VER)
inline unsigned long long atomicAdd(unsigned long long* address, unsigned long long value) {
  return static_cast<unsigned long long>(
      _InterlockedExchangeAdd64(reinterpret_cast<volatile long long*>(address), static_cast<long long>(value)));
}
inline unsigned int atomicAdd(unsigned int* address, unsigned int value) {
  return static_cast<unsigned int>(
      _InterlockedExchangeAdd(reinterpret_cast<volatile long*>(address), static_cast<long>(value)));
}
inline int atomicAdd(int* address, int value) {
  return static_cast<int>(_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(address), static_cast<long>(value)));
}
#else
inline unsigned long long atomicAdd(unsigned long long* address, unsigned long long value) {
  return __atomic_fetch_add(address, value, __ATOMIC_RELAXED);
}
inline unsigned int atomicAdd(unsigned int* address, unsigned int value) {
  return __atomic_fetch_add(address, value, __ATOMIC_RELAXED);
}
inline int atomicAdd(int* address, int value) { return __atomic_fetch_add(address, value, __ATOMIC_RELAXED); }
#endif
