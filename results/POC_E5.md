# PoC E5 loader validation results

## Status

Software pipeline: **pass on fixture/synthetic smoke data**  
Renderer-backed PoC dataset: **not available / not assessed**

## Checks completed

- Manifest validator passes committed tiny fixture: 24 files checked.
- Negative tests catch injected NaN, wrong shape, and missing file.
- EXR -> memmap round trip is bit-exact for half-float data (test compares `uint16` bit patterns).
- Synthetic smoke dataset validator: 144 files checked.

## Throughput measurement

Raw JSON: `results/poc_e5_loader_benchmark.json`

- Host: Apple M4 macOS arm64, CPU-only test host
- Commit recorded in JSON
- Crop size: 32x32 smoke crops (not final 128x128)
- Batch size: 16
- Workers: 0
- Measured throughput: 23,982.7 crops/s over 2.000 s

This is a smoke throughput number only. It does not prove the loader is not the bottleneck for the real 128x128 CUDA training run. That check requires GPU utilization during PoC E6 on the RTX 4070 Ti SUPER.
