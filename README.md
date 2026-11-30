# Lumen

A Monte Carlo path tracer project with a learned single-frame U-Net denoiser. This repository currently contains the denoiser data contract, EXR/data pipeline, training/inference tooling, evaluation harness, ablation runner, GPU job queue, and CI scaffolding.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e 'python/[dev]'
pytest -q python/tests
```

C++ CI smoke build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```


## Current integration status

The renderer, CUDA backend, real PoC dataset, dataset v1, and NVIDIA measurement host are not present in this checkout. Consequently the repository contains complete software plumbing plus honest smoke results, but H5/G2/full-training acceptance remains unpassed until renderer-backed data and the RTX 4070 Ti SUPER run exist. Synthetic smoke outputs are explicitly labelled and must not be reported as renderer evidence.

Detailed module notes:

- `docs/DATA_CONTRACT.md`
- `docs/TRAINING.md`
- `docs/INFERENCE.md`
- `docs/GPU_BOOKING.md`
- `docs/G2_PIPELINE.md`
- `docs/OIDN.md`
- `docs/MODEL_CARD.md`

## Pipeline commands

```bash
# Validate a dataset against the v1 contract.
lumen-validate-dataset data/fixtures/tiny

# Convert EXR frames to per-split memmaps.
lumen-convert-dataset data/fixtures/tiny build/memmaps/tiny

# Measure loader throughput.
lumen-benchmark-loader build/memmaps/tiny --split train --crop-size 32 --seconds 5 --workers 0

# Train. Use a small config for smoke tests or configs/train/full.yaml for the real run.
lumen-train configs/train/toy.yaml

# Resume after interruption.
lumen-train configs/train/toy.yaml --resume outputs/toy/checkpoints/last.pt

# Denoise a frame directory or a dataset split.
lumen-infer outputs/toy/checkpoints/best.pt data/fixtures/tiny/toy/0000 --output results/denoised/toy/0000

# Evaluate method outputs against references.
lumen-evaluate data/fixtures/tiny --split train --methods smoke=results/denoised --output results/evaluation.csv

# Run the sequential GPU queue.
python tools/run_jobs.py --repo-root . --watch
```

## Layout

- `python/src/lumen/` — denoiser package and CLIs
- `schemas/manifest.schema.json` — dataset manifest schema v1
- `docs/DATA_CONTRACT.md` — file layout and data semantics
- `tools/run_jobs.py` — sequential GPU job queue
- `configs/train/` — reproducible training configurations
- `configs/ablations/` — A1-A4 ablation configurations
- `results/` — raw experiment outputs; committed result files must name hardware and commit hash
- `jobs/` — local GPU queue state

## Inference contract

Inference demodulates noisy colour by albedo, pads the frame to the U-Net stride, runs the network, crops back to the original size, remodulates by albedo, and writes half-float linear EXR. Timing is synchronized and reported as the median after warm-up. On CUDA the model runs in fp16; CPU/MPS fallback is explicit in the timing JSON.

## Reproducibility

Use clean trees for queued jobs. The job runner refuses a dirty tree unless `--allow-dirty` is passed. Model checkpoints store the training config, seed, epoch, and git commit. Validation PSNR/SSIM are written every epoch to `validation_log.csv`.
