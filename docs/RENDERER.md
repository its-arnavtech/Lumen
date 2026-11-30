# Renderer notes

How the shared core works and the conventions every back end follows. The
data contract (#6) is the authority for file layout; this page documents what
the renderer puts into those files.

## One estimator, two back ends (D2)

`src/lumen/core/` is header-only and compiled twice: as plain C++ (host
renderer, CPU back end, tests) and by nvcc as `__host__ __device__` code (GPU
back end). `trace_path()` in `integrator.h` traces one camera path; back ends
only differ in how they loop over pixels and samples.

Device-reachable code avoids the STL, exceptions, virtual calls and dynamic
allocation. Host-only helpers (scene building, BVH construction, I/O) live in
`src/lumen/scene`, `src/lumen/bvh` and `src/lumen/io`.

## Random numbers (D4)

Every random number is `hash(pixel, sample, seed, dimension)` (PCG hash).
Consequences:

- CPU and GPU draw identical streams regardless of thread scheduling, so a
  multithreaded CPU render is bit-identical to the serial host renderer.
- A single pixel or sample can be re-traced in isolation for debugging.
- `seed` selects an independent stream. The dataset generator gives every
  noisy render and every reference of every frame its own seed.

`pixel = y * width + x`, so changing the resolution changes the noise pattern.

## Estimator

Unidirectional path tracing with next-event estimation on the quad area
lights and multiple importance sampling (power heuristic) against BSDF
sampling. Russian roulette starts at bounce `rr_depth` (default 3) with
survival probability `min(max(throughput), 0.95)`; `max_depth` (default 8) is
a hard limit.

| Material | Sampling | Notes |
| --- | --- | --- |
| Diffuse | cosine-weighted | optional procedural 3D checker |
| Mirror | delta reflection | tint = `albedo` |
| Glass | delta, Fresnel-weighted choice of reflection or refraction | exact dielectric Fresnel, total internal reflection, radiance scaled by `(eta_i/eta_t)^2` on refraction |
| Emissive | absorbs | emission added with full weight (not light-sampled) |
| Quad light | NEE + MIS | one-sided, emits towards `cross(edge_u, edge_v)`, opaque from both sides |

Any surface can also carry `emission` (two-sided, not light-sampled), which
the multi-bounce furnace test uses. The constant environment is only reached
by BSDF sampling.

Non-finite samples are zeroed before accumulation so a NaN can never poison an
image. `clamp > 0` clamps per-sample luminance; it is biased and off by
default (references are never clamped).

## AOVs (first hit)

| Buffer | Value |
| --- | --- |
| albedo | surface reflectance (checker evaluated); **1.0** for mirror, glass, emitters and the background |
| normal | geometric normal facing the camera ray, in camera space: x right, y up, z towards the viewer (the camera looks down -z); in [-1, 1]; **0** for the background |
| depth | distance along the view axis, `dot(p - camera, forward)`, scene units; **0** for the background |

AOVs are averaged over the pixel's samples (sub-pixel jitter), so edges are
anti-aliased. `render_aov_host` computes them without shading; its primary
rays are identical to the beauty pass with the same seed and sample indices.

## Ray counting

Every `closest_hit` (camera and bounce rays) and every shadow-ray `occluded`
call counts as one ray. Mrays/s = rays / (render ms x 1000), timing excludes
file I/O.

## Scenes

The PoC scenes S0-S4 are built in code (`src/lumen/scene/builtin.cpp`), with an
orbit camera path each for dataset generation. `lumen_render --list-scenes`
prints them. Scene units are roughly metres at unit scale; the ray offset
epsilon is `1e-4`.

![S1 Cornell box, host renderer, 512 spp](images/s1_host_512spp.png)
![S2 mirror and glass, host renderer, 1024 spp](images/s2_host_1024spp.png)

## GPU back end

`GpuRenderer` uploads the scene once and runs one thread per pixel
(`--backend gpu`, default blocks of 16x8). Two details matter for correctness:

- **Launch splitting.** A render is split into launches of about 4M path
  samples so no kernel runs long enough to trip the Windows GPU watchdog
  (TDR, ~2 s). Results do not depend on the split.
- **Summation order.** Each pixel's running sums live in global memory and
  samples are added in sample order, exactly like the host loop, then divided
  by `spp` on the host. With identical per-sample values the images would be
  bit-identical; in practice nvcc contracts multiply-adds into FMAs and the
  device math library differs from the host's in the last bits, so a few
  paths diverge (Russian roulette and Fresnel decisions). Configure with
  `-DLUMEN_CUDA_FMAD=OFF` to disable contraction when bisecting parity.

Timing uses CUDA events around the kernel launches only (no uploads, no copies,
no file I/O). The renderer reports the device memory held by the scene and the
frame buffers and the peak device memory in use (NFR-2).
