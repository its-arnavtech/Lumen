# src/lumen/core/

Header-only shared core compiled for host and device (`__host__ __device__`, PDD D2): `vec3.h` math, `rng.h` counter-based RNG (D4), `camera.h`, `scene_types.h` POD scene + BVH node layout, `intersect.h` primitive tests and BVH traversal, `bsdf.h` materials, `integrator.h` the path tracer. No STL, exceptions or allocation in device-reachable code. See docs/RENDERER.md.
