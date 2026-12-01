# GPU performance pass (#27)

Measured on the dev laptop (RTX 4060 Laptop GPU, sm_89, 24 SMs, CUDA 13.5).
Laptop clocks ramp and throttle, so single runs vary by 10-30%. Every number
below is the median of alternating A/B runs; treat differences under ~5% as
noise. Re-measure on the RTX 4070 Ti SUPER for the report.

## Profile of the original kernel

`lumen_bench blocks` prints the kernel's static profile
(`GpuRenderer::kernel_info()`: `cudaFuncGetAttributes` plus occupancy queries).
Nsight Compute was not available on this machine.

| | Before | After |
| --- | --- | --- |
| Registers per thread | 96 | 64 |
| Local memory per thread | 256 B (BVH stack) | 624 B (stack with entry distances + a small spill) |
| Occupancy at 128-thread blocks | 33-42% (register-limited) | 67% |

The path tracer is latency-bound: each thread walks a different BVH path, so
hiding memory latency with more resident warps matters more than anything else.
Block shape barely matters: every shape of 32-128 threads lands within noise,
and 256-thread blocks lose occupancy. 16x8 stays the default.

## Changes and their effect

Applied one at a time (S3 = random triangles, the BVH-heavy worst case):

| Step | S3 100k Mrays/s | S1 Mrays/s | Notes |
| --- | --- | --- | --- |
| Baseline | ~88-91 | ~1,970 | 96-103 registers |
| `__launch_bounds__(128, 8)` (64-register cap) | 106 | 2,180 | occupancy 33% -> 67%. 48 or 40 registers help S3 slightly but spill badly on S1/S2 (-10% to -50%) |
| Read-only 16-byte vector loads for nodes and triangles (`__ldg` float4; `Triangle` and `BvhNode` are `alignas(16)`, triangles grow from 40 to 48 bytes) | 114 | 2,315 | |
| Traversal stack stores each far child's entry distance; subtrees beyond the current hit are dropped on pop without loading the node | 130 | 2,356 | shared core, so the host gets it too |
| SAH leaf size 2/4/8, intersect/traversal cost ratios 0.5-2 | no change | | the default SAH already yields leaves of <= 3 triangles |
| `-use_fast_math` (`-DLUMEN_CUDA_FAST_MATH=ON`) | no change | +19% | S4 +22%; parity unchanged (S2 MAE 0.0139% vs 0.0138%). Off by default; a team decision for DECISIONS.md |

## Before / after (same machine, alternating runs, median of 5)

`lumen_render --backend gpu --res 512`: pre-#27 build (commit `8261314`) against this branch.

| Scene | Size | Before Mrays/s | After Mrays/s | Speedup |
| --- | --- | --- | --- | --- |
| s2_mirror_glass | 512x512, 512 spp | 6,440 | 6,722 | 1.04x |
| s1_cornell | 512x512, 128 spp | 1,916 | 2,284 | 1.19x |
| s4_unseen | 512x512, 128 spp | 2,124 | 2,521 | 1.19x |
| s3_triangles, 10k | 512x512, 64 spp | 190 | 262 | 1.38x |
| s3_triangles, 100k | 512x512, 32 spp | 83 | 117 | 1.42x |
| s3_triangles, 1M | 512x512, 16 spp | 38 | 53 | 1.39x |

Images are unchanged: the tuned and simple kernels give bit-identical results
(`gpu.tuned_and_simple_kernels_agree`), and E2 parity is the same as before.
The host BVH timings before and after are within the laptop CPU's run-to-run
noise (1,900-2,330 ns per ray at 100k triangles for both).

## Two kernels (PDD R2)

`kernels.cuh` is compiled twice:

| Variant | File | Loads | Register cap | Block limit |
| --- | --- | --- | --- | --- |
| `Kernel::kTuned` (default) | `gpu_kernels_tuned.cu` | `__ldg` float4 | 64 (`__launch_bounds__(128, 8)`) | 128 threads |
| `Kernel::kSimple` | `gpu_kernels_simple.cu` | plain | none | 1024 threads |

Switch with `GpuOptions::kernel` or `lumen_render --kernel simple`. If a
future change breaks the tuned kernel, the simple one is the fallback and the
debugging reference.

## Commands

```
lumen_bench blocks --scene s3_triangles --triangles 100000 --spp 8   # kernel profile + block sweep
lumen_bench blocks ... --max-leaf 8 --intersect-cost 2               # BVH builder variants
lumen_bench throughput --scene s1_cornell --kernel simple             # simple vs tuned
lumen_render --scene s2_mirror_glass --backend gpu --block 8x16       # any block shape <= 128 threads
```

## Where the remaining time goes

At 100k-1M random triangles the GPU traces 50-130 Mrays/s, with
1.2-6.7 Grays/s on analytic scenes. The random soup is a deliberately hostile
BVH case (overlapping boxes, SAH cost ~150 at 100k triangles). The next steps,
if the dataset's `mesh_cluster` scene turns out to need them, would be a
wavefront (per-bounce) kernel to cut divergence and a wider (4- or 8-ary) BVH
to cut stack traffic. Neither is needed for the v1 budget (DATASET_V1.md).

## Benchmark sweeps (#33)

`tools/run_sweep.py` runs the RQ1/RQ2 grid from `configs/bench/sweep_default.json`
(back end x scene x triangle count x resolution x spp) through
`lumen_bench sweep`, and writes `results/bench/sweep_<timestamp>_<sha>.csv`,
`latest.csv` and `sweep_summary.md`. Every row carries the commit and the
environment block. Host cells above `host_max_paths` are logged as skipped;
the multithreaded CPU back end (#10) joins the grid as backend `cpu`.
