# PoC E2-E4 results (harness output)

Run 20261129-212244 at commit `c2a59d41e716` on NVIDIA GeForce RTX 4060 Laptop GPU (driver 610.74, CUDA 13.5.37), Intel(R) Core(TM) Ultra 9 185H.

Not the PDD target GPU (RTX 4070 Ti SUPER): development numbers only. Re-run on the target machine before entering values in the results log (#21).

## E2: CPU vs GPU parity (H2)

| Scene | Size | MAE (% of mean) | Threshold | Result | Sampled paths diverging |
| --- | --- | --- | --- | --- | --- |
| s1_cornell | 256x256, 1024 spp | 0.0001% | < 1% | PASS | 0 / 256 |
| s2_mirror_glass | 256x256, 1024 spp | 0.0085% | < 2% | PASS | 1 / 256 |

CPU side: serial host renderer (bit-identical to the multithreaded CPU back end by design, #10).

## E3: throughput and speedup (H3)

| Back end | Median ms (min-max) | Mrays/s |
| --- | --- | --- |
| gpu | 11.3 (8.8-11.4) | 4407.0 |
| cpu_all_threads | pending #10 | pending #10 |
| cpu_1_thread | 4440.8 (4112.8-4447.1) | 11.3 |

GPU speedup over **one** CPU thread: 391.5x. H3 is defined against all threads; that ratio needs the multithreaded CPU back end (#10). GPU throughput 4407 Mrays/s vs the 50 Mrays/s lever threshold: above.

## E4: BVH scaling (H4)

| Triangles | Build ms | BVH MB | Host BVH ns/ray | Host brute ns/ray | Speedup | Hits identical | GPU BVH ns/ray |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 0.8 | 0.07 | 582 | 15732 | 27.0x | yes (100%) | 6.25 |
| 10,000 | 8.3 | 0.66 | 1266 | 153764 | 121.5x | yes (100%) | 16.59 |
| 100,000 | 98.7 | 6.58 | 3088 | 1657856 | 536.8x | yes (100%) | 35.26 |
| 1,000,000 | 1187.9 | 65.74 | 9217 | n/a | n/a | n/a (brute skipped) | 43.63 |

H4 at 100k triangles: speedup 537x (target >= 50x), hits identical: True -> **PASS**.

![time per ray](e4/time_per_ray.svg)

