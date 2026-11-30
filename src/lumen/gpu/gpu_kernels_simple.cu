// Simple render kernels: plain loads and no register cap, as before the
// performance pass. Kept as a reference for debugging (PDD R2). Select with
// GpuOptions::kernel = Kernel::kSimple (lumen_render --kernel simple).
#define LUMEN_GPU_SIMPLE_LOADS
#define LUMEN_KERNEL_NS simple
#define LUMEN_KERNEL_BOUNDS
#define LUMEN_KERNEL_MAX_THREADS 1024
#include "lumen/gpu/kernels.cuh"
