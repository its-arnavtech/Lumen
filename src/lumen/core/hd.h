// Host/device annotations for the shared core (PDD decision D2).
//
// Everything under lumen/core/ is compiled twice: as plain C++ for the CPU
// back end and the tests, and by nvcc as __host__ __device__ code for the GPU
// back end. Device-reachable code must therefore avoid the STL, exceptions,
// virtual functions and dynamic allocation.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define LUMEN_HD __host__ __device__
#define LUMEN_HDI __host__ __device__ __forceinline__
#else
#define LUMEN_HD
#define LUMEN_HDI inline
#endif

namespace lumen {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvPi = 0.31830988618379067154f;
constexpr float kInfinity = 1e30f;

// Self-intersection offset for secondary rays, in scene units. Scenes are
// authored at roughly unit scale (boxes a few units across).
constexpr float kRayEpsilon = 1e-4f;

}  // namespace lumen
