# CPU back end thread scaling

demo, 256x256, 16 spp, median of 3. Run 20261130-134521 at commit `92846c530c92` on Intel(R) Xeon(R) Processor @ 2.10GHz (2 logical cores), Linux 6.18.44-fc-v880.

| Back end | Threads | Median ms (min-max) | Mrays/s | Speedup vs 1 thread | Efficiency |
| --- | --- | --- | --- | --- | --- |
| host | 1 | 442.8 (430.1-446.5) | 9.8 | - | - |
| cpu | 1 | 440.1 (394.3-440.8) | 9.9 | 1.00x | 100% |
| cpu | 2 | 201.4 (199.6-235.9) | 21.6 | 2.19x | 109% |

`host` is the serial reference renderer; `cpu` is the multithreaded back end. Both produce bit-identical images. Not hand-vectorized (PDD D2): scaling is thread-level only.
