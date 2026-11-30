# CUDA emulation (checking tool)

`-DLUMEN_CUDA_EMU=ON` builds the CUDA back end **without a GPU and without nvcc**: the real
`gpu_render.cu`, `kernels.cuh` and `tests/test_core_cuda.cu` are compiled as plain C++ against
`cuda_runtime.h` in this folder, which re-implements the small slice of the CUDA runtime Lumen
uses on host threads. It is for checking the GPU code on laptops and CI runners that have no
GPU. It is not a back end: the device name it reports is
`Lumen CUDA emulation (host CPU threads, NOT a GPU)`, `lumen_render --json` carries
`"emulated": true`, and its timings must never be logged as GPU numbers (NFR-6).

```sh
cmake -S . -B build-emu -DLUMEN_CUDA_EMU=ON      # LUMEN_CUDA must not be ON
cmake --build build-emu -j
ctest --test-dir build-emu                       # includes core_cuda, gpu and golden_gpu
```

## How it works

* `rewrite.cmake` rewrites `kernel<<<grid, block>>>(args)` into
  `lumen_emu::launch_cfg(grid, block).run(kernel, args)` for every `.cu` and `.cuh` file at
  build time (copies under `<build>/cuda_emu/gen`, `#line` points compiler messages at the
  original). Nothing in the sources is edited.
* `cuda_runtime.h` defines `__global__`, `__device__`, `__launch_bounds__`, `threadIdx` /
  `blockIdx` / `blockDim` / `gridDim` (thread-local), `dim3`, `atomicAdd`, device memory
  (`cudaMalloc` / `cudaMemcpy` / `cudaMemset` / `cudaFree` with a usage counter for
  `cudaMemGetInfo`), events, error state, device properties and occupancy queries.
* A launch runs the blocks of the grid concurrently on `LUMEN_EMU_THREADS` host threads
  (default: all cores); the threads of one block run one after another. Launches are
  synchronous.

## What a green run shows, and what it does not

Shows (all of it exercised by the existing `gpu.*`, `core_cuda.*` and `golden_gpu.*` tests):
the kernel and host code are well-formed and agree with the host renderer; pixel indexing,
the bounds guard at the image edge, sample accumulation across launch splits, ray counting,
scene upload (spheres, planes, triangles, lights, materials, BVH, triangle ids), buffer reuse
between renders, normalisation. Sanitizer builds (`-fsanitize=address,undefined` and
`-fsanitize=thread`, `LUMEN_OPENMP=OFF`) find out-of-bounds accesses and data races between
blocks in the same code.

Does not show: anything that depends on the hardware or on nvcc's code generation. That is
warp divergence behaviour, memory coalescing, register allocation and spills, `__CUDA_ARCH__`
code paths (the tuned kernel's read-only vector loads), FMA contraction (`LUMEN_CUDA_FMAD`),
`-use_fast_math`, driver / watchdog limits, performance. Under emulation the tuned and simple
kernels are the same code, and `KernelInfo` reports 0 registers. A run on the target GPU is
still required for those, and for every number that goes into `results/`.

## Fault-injection check

The suite was checked by planting faults in the emulated build and confirming the tests turn
red: transposed pixel index, launch split restarting at sample 0, grid rounded down, ray
counter not reset or not incremented, bounds guard removed, AOV accumulation dropped, buffers
not zeroed between renders, wrong normalisation, triangle ids not uploaded. Two gaps were
found and closed this way (the odd-resolution test did not compare against the host; the AOV
test did not compare albedo). A BVH that is silently switched off cannot be caught by a
correctness test: the image is identical and only the speed changes.
