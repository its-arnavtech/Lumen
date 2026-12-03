# PoC E2-E4 results (harness output)

Run 20261202-221050 at commit `51c0e049c390` on NVIDIA GeForce RTX 4060 Laptop GPU (driver 610.74, CUDA runtime 13.3), Intel(R) Core(TM) Ultra 9 185H.

Not the PDD target GPU (RTX 4070 Ti SUPER): development numbers only. Re-run on the target machine before entering values in the results log (#21).

## E3: throughput and speedup (H3)

| Back end | Median ms (min-max) | Mrays/s |
| --- | --- | --- |
| gpu | 10.7 (10.7-10.7) | 4680.0 |
| cpu_all_threads | 303.5 (290.0-306.6) | 164.7 |
| cpu_1_thread | 3098.2 (3039.6-3172.3) | 16.1 |

GPU speedup over the multithreaded CPU back end (all threads, not hand-vectorized, PDD D2): **28.4x** (H3 target >= 10x: PASS).
GPU speedup over one CPU thread: 290.1x.
GPU throughput 4680 Mrays/s vs the 50 Mrays/s lever threshold: above.

