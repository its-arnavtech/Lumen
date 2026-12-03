# Lumen

A from-scratch Monte Carlo path tracer with two back ends (multithreaded CPU
and CUDA GPU) and a learned denoiser: a small U-Net that turns a 1-sample-per-pixel
render plus albedo, normal and depth buffers into a clean image.

Lumen is both a working renderer and a measured study: how much speed and
quality do the GPU and the AI denoiser each buy us? See the
[Product Development Document](Lumen_Product_Development_Document.docx) and the
[Proof of Concept](Lumen_Proof_of_Concept.docx). Work is tracked in the
[roadmap issue](https://github.com/its-arnavtech/Lumen/issues/43).

## Quick start

Build (CUDA optional; see [Building](#building)), then render and denoise in one command with the
trained model that ships in `models/` (`v1_lean.lwt`, trained on dataset v1; `poc_toy.lwt` is the smaller PoC model):

```
build/apps/lumen_render --scene demo --backend gpu --res 1024x768 --spp 1 --denoise models/v1_lean.lwt --png demo.png --png-noisy demo_1spp.png
build/apps/lumen_live --scene demo --res 1280x720 --denoise models/v1_lean.lwt   # interactive viewer (Windows)
```

On Windows, `demo.bat` runs the whole demo: the same frame on the CPU and the GPU, 1 spp before and
after the denoiser, a 4096-spp reference (all in `renders/demo_stills/`), then the live viewer
(`demo.bat live` for the viewer alone, `demo.bat replay` for the replay viewer with noisy, denoised and
reference side by side; [docs/DEMO.md](docs/DEMO.md) has the script and controls).

`--scene` takes a built-in name (`--list-scenes`) or any JSON scene file (`scenes/`,
[format](docs/SCENE_FORMAT.md)); OBJ meshes can be referenced from it. Without a GPU, use
`--backend cpu`; the denoiser then runs on the CPU, which is correct but slow.

![1 spp render (left) and the same frame denoised by models/v1_lean.lwt (right), 23 ms end to end](docs/images/demo_v1_noisy_vs_denoised.png)

Denoiser on the unseen test scenes of dataset v1 (`gallery`, `held_out`, 60 frames at 512x512, 1 spp;
RTX 4060 Laptop GPU; [full table](results/eval/v1_lean_test/summary.md)):

| Method | PSNR (gamma) | SSIM | Linear RMSE | ms / frame |
| --- | --- | --- | --- | --- |
| noisy 1 spp | 19.19 | 0.182 | 0.287 | |
| Gaussian / joint bilateral (CPU) | 25.20 / 25.19 | 0.523 / 0.521 | 0.134 / 0.135 | 64 / 2,006 |
| a-trous (CPU) | 29.73 | 0.887 | 0.271 | 3,339 |
| **Lumen U-Net, CUDA kernels** | **32.82** | **0.904** | **0.075** | **5.1** |
| Lumen U-Net, PyTorch fp16 | 32.82 | 0.904 | 0.075 | 7.5 |

Effective speedup (RQ4, [results/e7](results/e7/summary.md)): the denoised 1-spp frame matches a plain render of
64 spp on the unseen `held_out` scene (6.8x less time end to end) and 128 spp on `demo` (11.3x). The GPU back end is
28x faster than all 22 CPU threads and 290x faster than one ([results/e3](results/poc_e2_e4_summary.md)).

Train your own model end to end (render the dataset, train, export, evaluate against the classical
baselines), resumable at every step:

```
pip install -e "python/[dev]"         # PyTorch with CUDA: see ENVIRONMENT.md
python tools/run_denoiser_pipeline.py  # dataset v1 lean -> models/v1_lean.lwt -> results/eval/
```

Results and how they were measured: [results/](results/), [docs/DENOISER_NATIVE.md](docs/DENOISER_NATIVE.md).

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
| `src/lumen/gpu/` | CUDA back end, CUDA denoiser (tensor-core U-Net inference) |
| `src/lumen/denoise/` | Denoiser weight loader and CPU reference ([docs](docs/DENOISER_NATIVE.md)) |
| `python/` | Denoiser package: data contract, training, PyTorch inference, evaluation |
| `models/` | Trained denoiser weights (`.lwt`, from `lumen-export-weights`) |
| `apps/` | Command-line tools (`lumen_render`, `lumen_denoise`, `lumen_live`, `lumen_dataset`, ...) |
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

## Denoiser (Python package)

The learned denoiser lives in `python/` as the `lumen-denoiser` package: data
contract and validator, EXR-to-memmap converter, PyTorch crop dataset, U-Net,
training with resume, full-frame inference with albedo demodulation and fp16,
evaluation, ablation runner and a sequential GPU job queue.

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e 'python/[dev]'
pytest -q python/tests
```

```bash
lumen-validate-dataset data/fixtures/tiny                       # check a dataset against the contract
lumen-convert-dataset data/fixtures/tiny build/memmaps/tiny     # EXR frames -> per-split memmaps
lumen-benchmark-loader build/memmaps/tiny --split train --crop-size 32 --seconds 5 --workers 0
lumen-train configs/train/toy.yaml                              # configs/train/full.yaml for the real run
lumen-train configs/train/toy.yaml --resume outputs/toy/checkpoints/last.pt
lumen-infer outputs/toy/checkpoints/best.pt data/fixtures/tiny/toy/0000 --output results/denoised/toy/0000
lumen-evaluate data/fixtures/tiny --split train --methods smoke=results/denoised --output results/evaluation.csv
python tools/run_jobs.py --repo-root . --watch                  # sequential GPU queue
```

| Doc | Topic |
| --- | --- |
| [docs/DATA_CONTRACT.md](docs/DATA_CONTRACT.md) | dataset layout, pixel semantics, manifest schema |
| [docs/TRAINING.md](docs/TRAINING.md) | training configs, checkpoints, resume |
| [docs/INFERENCE.md](docs/INFERENCE.md) | full-frame inference, timing |
| [docs/GPU_BOOKING.md](docs/GPU_BOOKING.md) | overnight GPU job queue |
| [docs/G2_PIPELINE.md](docs/G2_PIPELINE.md) | Gate G2 command chain |
| [docs/OIDN.md](docs/OIDN.md) | Intel Open Image Denoise comparison |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | model card |
| [DECISIONS.md](DECISIONS.md), [CONTRIBUTING.md](CONTRIBUTING.md) | decision log, contribution workflow |
