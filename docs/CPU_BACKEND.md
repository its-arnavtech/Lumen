# CPU back end (FR-3, #10)

The multithreaded CPU renderer is the correctness oracle (PDD §8.3) and the CPU
side of every CPU-vs-GPU number. `src/lumen/render/cpu_render.{h,cpp}`.

```
build/apps/lumen_render --scene demo --backend cpu --res 512 --spp 64 --png demo.png
build/apps/lumen_render --scene demo --backend cpu --threads 1 --progress --out-dir out/demo
```

| Option | Meaning |
| --- | --- |
| `--backend cpu` | multithreaded back end (`host` is the serial reference, `gpu` the CUDA back end) |
| `--threads N` | worker threads; default is every hardware thread, `1` is the single-thread benchmark |
| `--progress` | percentage on stderr |

`lumen_dataset --backend cpu` renders dataset frames on the CPU, and
`lumen_bench throughput` / `lumen_bench sweep` report CPU rows from it
(`cpu_all_threads`, or `cpu_N_threads` when `--threads N` caps it).

## How it works

The image is cut into 16x16 tiles; threads pick tiles up dynamically (OpenMP
`schedule(dynamic, 1)`, or a `std::thread` pool with an atomic tile counter
when the build has no OpenMP: `-DLUMEN_OPENMP=OFF`). Each pixel runs exactly the
loop of the serial renderer (same `trace_path()`, same sample order, same
float accumulation), and every random number is a hash of
(pixel, sample, seed, dimension), so the result does not depend on how tiles
land on threads.

**Bit-identical to the serial reference for any thread count.** The `cpu.*`
tests compare beauty and all AOVs bit for bit against `render_host()` for
1, 2, 3 and 8 threads, tile sizes 1 to 64, odd image sizes, glass, mirror and
triangle scenes, and also check the ray counter (an integer sum of per-tile
counts, so it is exact too).

## Timing

`RenderStats::milliseconds` covers the render only, never file I/O. Mrays/s is
rays / (ms x 1000) from the shared ray counter, the same definition as the GPU
back end (camera, bounce and shadow rays all count).

## Scaling

`python tools/run_cpu_scaling.py` renders one scene with 1, 2, 4, ... threads
(median of 3), compares against the serial reference and writes
`results/cpu/scaling.md` and a CSV with the commit hash and environment block
(NFR-6). The committed table was measured on the 2-vCPU development sandbox, so
it shows the 1 to 2 thread step only, on a shared VM whose timings are noisy (an
efficiency a little above 100% is measurement noise, not real superlinear
scaling); **re-run it on the target machine**
before quoting a CPU throughput in the report.

## Limits (PDD D2 honesty note)

The CPU back end is optimized (Release build) and multithreaded, but **not
hand-vectorized**: no SIMD ray packets, no explicit AVX. Its speedup over one
thread is thread-level only. The report must say so whenever it quotes the
GPU-over-CPU ratio (RQ1, M3), because a vectorized CPU renderer would narrow
the gap.
