# Intel Open Image Denoise comparison

OIDN is an off-the-shelf comparison method only. It is not part of the Lumen solution and must be labelled that way in tables, charts, and the report.

## Installation

Install Intel Open Image Denoise so `oidnDenoise` is on `PATH`, or pass `--executable /path/to/oidnDenoise`. Use an OIDN build with EXR support and HDR/albedo/normal auxiliary input support.

## Commands

```bash
# One frame.
lumen-oidn data/dataset_v1/gallery/0000 --output results/oidn/gallery/0000 --seed 0

# Every frame in a split.
lumen-oidn data/dataset_v1 --split test --output results/oidn --seed 0

# Add the outputs to evaluation.
lumen-evaluate data/dataset_v1 --split test \
  --methods lumen_unet=results/denoised oidn=results/oidn \
  --output results/evaluation.csv --summary-output results/evaluation_summary.csv
```

The adapter writes `oidn_status.json` per frame with command, return code, wall time including I/O, output path, commit hash, and `comparison_only: true`. If OIDN is unavailable, it writes an explicit `unavailable` status instead of silently omitting the baseline.

## 512x512 timing

OIDN's own optimized device timing should be measured on the RTX 4070 Ti SUPER with the same warm-up/median protocol as Lumen where the OIDN tooling exposes it. The adapter currently records wall time including process startup and I/O, so that number is a conservative upper bound and must not be compared directly with synchronized in-process Lumen timing.
