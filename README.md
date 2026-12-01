# Lumen

A from-scratch Monte Carlo path tracer with two back ends (multithreaded CPU
and CUDA GPU) and a learned denoiser: a small U-Net that turns a 1-sample-per-pixel
render plus albedo, normal and depth buffers into a clean image.

Lumen is both a working renderer and a measured study: how much speed and
quality do the GPU and the AI denoiser each buy us? See the
[Product Development Document](Lumen_Product_Development_Document.docx) and the
[Proof of Concept](Lumen_Proof_of_Concept.docx). Work is tracked in the
[roadmap issue](https://github.com/its-arnavtech/Lumen/issues/43).

## Layout

| Path | Contents |
| --- | --- |
| `src/lumen/core/` | Shared core compiled for host and device (`__host__ __device__`): math, RNG, camera, intersection, BSDFs, integrator |
| `viewer/` | Replay viewer: one HTML page, opens frame directories and denoised outputs ([README](viewer/README.md)) |
| `scenes/` | Scene library: the seven dataset v1 scenes, the PoC/demo scenes as JSON, procedural OBJ meshes ([README](scenes/README.md), [previews](docs/scenes/previews.md)) |
| `src/lumen/scene/` | In-memory scene, scene builder, built-in PoC scenes, JSON scene loader and exporter, OBJ import |
| `src/lumen/bvh/` | BVH construction (host) |
| `src/lumen/io/` | Half-float EXR reader/writer |
| `src/lumen/render/` | Host reference renderer, multithreaded CPU back end |
| `src/lumen/gpu/` | CUDA back end |
| `apps/` | Command-line tools (`lumen_render`, ...) |
| `tests/` | C++ unit tests (`ctest`) |
| `tools/` | Python helpers (environment capture, dataset driver, ...) |
| `configs/` | Dataset and benchmark configurations |
| `results/` | Logged experiment results (CSV) |
| `docs/` | Design notes |

## Building

Requirements: CMake 3.24+, a C++17 compiler (MSVC 2022, GCC or Clang) and,
for the GPU back end, a CUDA 12+ compiler (`nvcc`). The CUDA back end is
optional: without `nvcc` the CPU targets still build.

```
cmake -S . -B build -G Ninja           # LUMEN_CUDA=AUTO detects nvcc
cmake --build build
ctest --test-dir build --output-on-failure
```

- `-DLUMEN_CUDA=OFF` forces a CPU-only build, `-DLUMEN_CUDA=ON` fails if `nvcc` is missing.
- `-DLUMEN_CUDA_EMU=ON` builds the CUDA back end against a CPU emulation of the CUDA runtime, so the GPU code and its tests can be checked on a machine without a GPU (checking only, never a source of timings; see `src/lumen/gpu/emu/README.md`).
- `-DCMAKE_CUDA_ARCHITECTURES=89` is the default (Ada: RTX 4070 Ti SUPER, RTX 40-series laptops).
- With the Visual Studio generator, pass `--config Release` to `cmake --build` and `-C Release` to `ctest`.

## Rendering

```
build/apps/lumen_render --list-scenes
build/apps/lumen_render --scene s2_mirror_glass --backend gpu --res 512 --spp 1024 --png s2.png
build/apps/lumen_render --scene s1_cornell --backend cpu --res 128 --spp 64 --png-aov s1
```

`--backend host` is the serial reference renderer, `--backend cpu` the
multithreaded CPU back end (bit-identical to it; `--threads N`), `--backend gpu`
the CUDA back end. See [docs/RENDERER.md](docs/RENDERER.md) for conventions.

| Doc | Topic |
| --- | --- |
| [docs/RENDERER.md](docs/RENDERER.md) | estimator, materials, AOV conventions, BVH, EXR files |
| [docs/SCENE_FORMAT.md](docs/SCENE_FORMAT.md) | JSON scene file format, `lumen_scene` tool |
| [docs/CPU_BACKEND.md](docs/CPU_BACKEND.md) | multithreaded CPU back end, thread scaling, limits |
| [docs/DATASET.md](docs/DATASET.md), [docs/DATASET_V1.md](docs/DATASET_V1.md) | dataset generator, toy set, dataset v1 plan and budget |
| [docs/GPU_PERFORMANCE.md](docs/GPU_PERFORMANCE.md) | GPU profile, optimizations, benchmark sweeps |
| [docs/DEMO.md](docs/DEMO.md) | final-demo scene and assets |
| [docs/G3_FREEZE_CHECKLIST.md](docs/G3_FREEZE_CHECKLIST.md) | Gate G3 checklist, golden images |
| [results/](results/) | logged PoC and benchmark results |

![demo: 1 spp vs 4096 spp](docs/images/demo_noisy_vs_reference.png)

See [ENVIRONMENT.md](ENVIRONMENT.md) for the pinned toolchain and for
installing `nvcc` from pip wheels without admin rights.
