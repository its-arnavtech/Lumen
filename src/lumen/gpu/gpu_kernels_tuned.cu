// Tuned render kernels (#27): read-only 16-byte vector loads for BVH nodes and
// triangles, and a 64-register cap (__launch_bounds__(128, 8)) that raises
// occupancy from 33% to 67% on sm_89.
#define LUMEN_KERNEL_NS tuned
#define LUMEN_KERNEL_BOUNDS __launch_bounds__(128, 8)
#define LUMEN_KERNEL_MAX_THREADS 128
#include "lumen/gpu/kernels.cuh"
