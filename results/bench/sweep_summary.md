# Benchmark sweep (harness output)

Run 20261129-220257 at commit `5f3c4032ac44` on NVIDIA GeForce RTX 4060 Laptop GPU (driver 610.74, CUDA 13.5.37), Intel(R) Core(TM) Ultra 9 185H.

Not the PDD target GPU: development numbers only; re-run on the RTX 4070 Ti SUPER for the report.

## RQ1: GPU speedup over the host renderer (one CPU thread)

Cells where both ran. The all-thread CPU back end (#10) replaces the host column when it lands.

| Scene | Resolution | spp | Host Mrays/s | GPU Mrays/s | Speedup |
| --- | --- | --- | --- | --- | --- |
| s1_cornell | 128 | 1 | 9.4 | 860 | 91x |
| s1_cornell | 128 | 4 | 9.1 | 1093 | 120x |
| s1_cornell | 128 | 16 | 9.0 | 1154 | 128x |
| s1_cornell | 128 | 64 | 8.8 | 1151 | 131x |
| s1_cornell | 256 | 1 | 8.9 | 1284 | 144x |
| s1_cornell | 256 | 4 | 8.7 | 1474 | 169x |
| s1_cornell | 256 | 16 | 9.0 | 1553 | 172x |
| s1_cornell | 512 | 1 | 9.0 | 1561 | 172x |
| s1_cornell | 512 | 4 | 8.9 | 1679 | 188x |
| s1_cornell | 1024 | 1 | 8.9 | 2013 | 226x |
| s2_mirror_glass | 128 | 1 | 8.3 | 1286 | 154x |
| s2_mirror_glass | 128 | 4 | 12.0 | 1905 | 159x |
| s2_mirror_glass | 128 | 16 | 15.6 | 2204 | 141x |
| s2_mirror_glass | 128 | 64 | 14.9 | 2295 | 154x |
| s2_mirror_glass | 256 | 1 | 16.6 | 2380 | 144x |
| s2_mirror_glass | 256 | 4 | 13.9 | 3908 | 281x |
| s2_mirror_glass | 256 | 16 | 16.4 | 4297 | 262x |
| s2_mirror_glass | 512 | 1 | 15.8 | 2754 | 175x |
| s2_mirror_glass | 512 | 4 | 16.3 | 4422 | 271x |
| s2_mirror_glass | 1024 | 1 | 16.5 | 3305 | 201x |
| s3_triangles (1,000 tris) | 128 | 1 | 4.0 | 225 | 56x |
| s3_triangles (1,000 tris) | 128 | 4 | 3.6 | 269 | 74x |
| s3_triangles (1,000 tris) | 128 | 16 | 3.6 | 290 | 80x |
| s3_triangles (1,000 tris) | 128 | 64 | 4.2 | 291 | 69x |
| s3_triangles (1,000 tris) | 256 | 1 | 3.9 | 475 | 121x |
| s3_triangles (1,000 tris) | 256 | 4 | 4.1 | 521 | 127x |
| s3_triangles (1,000 tris) | 256 | 16 | 4.2 | 543 | 128x |
| s3_triangles (1,000 tris) | 512 | 1 | 3.7 | 661 | 177x |
| s3_triangles (1,000 tris) | 512 | 4 | 3.9 | 710 | 183x |
| s3_triangles (1,000 tris) | 1024 | 1 | 4.0 | 660 | 164x |
| s3_triangles (1,000,000 tris) | 128 | 1 | 0.2 | 3 | 16x |
| s3_triangles (1,000,000 tris) | 128 | 4 | 0.3 | 5 | 17x |
| s3_triangles (1,000,000 tris) | 128 | 16 | 0.4 | 21 | 59x |
| s3_triangles (1,000,000 tris) | 128 | 64 | 0.4 | 27 | 73x |
| s3_triangles (1,000,000 tris) | 256 | 1 | 0.4 | 51 | 141x |
| s3_triangles (1,000,000 tris) | 256 | 4 | 0.4 | 50 | 134x |
| s3_triangles (1,000,000 tris) | 256 | 16 | 0.4 | 48 | 127x |
| s3_triangles (1,000,000 tris) | 512 | 1 | 0.4 | 40 | 109x |
| s3_triangles (1,000,000 tris) | 512 | 4 | 0.4 | 54 | 142x |
| s3_triangles (1,000,000 tris) | 1024 | 1 | 0.4 | 49 | 131x |
| s3_triangles (10,000 tris) | 128 | 1 | 0.7 | 20 | 28x |
| s3_triangles (10,000 tris) | 128 | 4 | 0.9 | 21 | 23x |
| s3_triangles (10,000 tris) | 128 | 16 | 1.4 | 20 | 14x |
| s3_triangles (10,000 tris) | 128 | 64 | 1.8 | 37 | 21x |
| s3_triangles (10,000 tris) | 256 | 1 | 1.6 | 74 | 47x |
| s3_triangles (10,000 tris) | 256 | 4 | 1.7 | 82 | 47x |
| s3_triangles (10,000 tris) | 256 | 16 | 1.8 | 107 | 59x |
| s3_triangles (10,000 tris) | 512 | 1 | 1.7 | 166 | 95x |
| s3_triangles (10,000 tris) | 512 | 4 | 1.8 | 186 | 104x |
| s3_triangles (10,000 tris) | 1024 | 1 | 1.8 | 229 | 130x |
| s3_triangles (100,000 tris) | 128 | 1 | 0.3 | 5 | 18x |
| s3_triangles (100,000 tris) | 128 | 4 | 0.5 | 6 | 13x |
| s3_triangles (100,000 tris) | 128 | 16 | 0.8 | 8 | 11x |
| s3_triangles (100,000 tris) | 128 | 64 | 0.8 | 19 | 24x |
| s3_triangles (100,000 tris) | 256 | 1 | 0.8 | 44 | 57x |
| s3_triangles (100,000 tris) | 256 | 4 | 0.8 | 49 | 62x |
| s3_triangles (100,000 tris) | 256 | 16 | 0.8 | 58 | 71x |
| s3_triangles (100,000 tris) | 512 | 1 | 0.8 | 109 | 137x |
| s3_triangles (100,000 tris) | 512 | 4 | 0.7 | 118 | 162x |
| s3_triangles (100,000 tris) | 1024 | 1 | 0.8 | 96 | 122x |

Median speedup over one thread: 127x across 60 cells. Small cells (1 spp at 128x128) understate the GPU: launch overhead dominates.

## RQ2: cost per path against triangle count (S3, largest cell per back end)

| Triangles | Back end | Resolution x spp | Mrays/s | ns per path |
| --- | --- | --- | --- | --- |
| 1,000 | gpu | 1024^2 x 64 | 618.3 | 4.1 |
| 10,000 | gpu | 1024^2 x 64 | 235.7 | 11.8 |
| 100,000 | gpu | 1024^2 x 64 | 109.8 | 28.7 |
| 1,000,000 | gpu | 1024^2 x 64 | 50.5 | 69.9 |
| 1,000 | host | 128^2 x 64 | 4.2 | 601.6 |
| 10,000 | host | 128^2 x 64 | 1.8 | 1543.9 |
| 100,000 | host | 128^2 x 64 | 0.8 | 3897.0 |
| 1,000,000 | host | 128^2 x 64 | 0.4 | 9643.9 |

192 cells, 36 skipped (host cells above host_max_paths).

