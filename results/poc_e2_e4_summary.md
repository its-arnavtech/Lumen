# PoC E2-E4 results (harness output)

Run 20261129-212244 at commit `c2a59d41e716` on NVIDIA GeForce RTX 4060 Laptop GPU (driver 610.74, CUDA 13.5.37), Intel(R) Core(TM) Ultra 9 185H.

Not the PDD target GPU (RTX 4070 Ti SUPER): development numbers only. Re-run on the target machine before entering values in the results log (#21).

## E2: CPU vs GPU parity (H2)

| Scene | Size | MAE (% of mean) | Threshold | Result | Sampled paths diverging |
| --- | --- | --- | --- | --- | --- |
| s1_cornell | 256x256, 1024 spp | 0.0001% | < 1% | PASS | 0 / 256 |
| s2_mirror_glass | 256x256, 1024 spp | 0.0085% | < 2% | PASS | 1 / 256 |

CPU side: serial host renderer (bit-identical to the multithreaded CPU back end, tested in `cpu.*`, #10).

## E3: throughput and speedup (H3)

| Back end | Median ms (min-max) | Mrays/s |
| --- | --- | --- |
| gpu | 10.7 (10.7-10.7) | 4680.0 |
| cpu_all_threads | 303.5 (290.0-306.6) | 164.7 |
| cpu_1_thread | 3098.2 (3039.6-3172.3) | 16.1 |

GPU speedup over the multithreaded CPU back end (all threads, not hand-vectorized, PDD D2): **28.4x** (H3 target >= 10x: PASS).
GPU speedup over one CPU thread: 290.1x.
GPU throughput 4680 Mrays/s vs the 50 Mrays/s lever threshold: above.

## E4: BVH scaling (H4)

| Triangles | Build ms | BVH MB | Host BVH ns/ray | Host brute ns/ray | Speedup | Hits identical | GPU BVH ns/ray |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 0.8 | 0.07 | 582 | 15732 | 27.0x | yes (100%) | 6.25 |
| 10,000 | 8.3 | 0.66 | 1266 | 153764 | 121.5x | yes (100%) | 16.59 |
| 100,000 | 98.7 | 6.58 | 3088 | 1657856 | 536.8x | yes (100%) | 35.26 |
| 1,000,000 | 1187.9 | 65.74 | 9217 | n/a | n/a | n/a (brute skipped) | 43.63 |

H4 at 100k triangles: speedup 537x (target >= 50x), hits identical: True -> **PASS**.

![time per ray](e4/time_per_ray.svg)

