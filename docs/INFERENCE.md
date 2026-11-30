# Inference instructions

## Single frame

```bash
lumen-infer outputs/full_v1/checkpoints/best.pt data/dataset_v1/gallery/0000 \
  --output results/denoised/gallery/0000 \
  --seed 0 --device cuda --warmup 3 --repeats 20
```

## Whole split

```bash
lumen-infer outputs/full_v1/checkpoints/best.pt data/dataset_v1 \
  --split test --output results/denoised --device cuda
```

The output layout is:

```text
<output>/<scene>/<frame>/denoised_s<seed>.exr
<output>/<scene>/<frame>/timing.json
```

## Algorithm

1. Load noisy beauty, albedo, normal, and depth EXRs.
2. Clamp fireflies using the checkpoint config.
3. Divide noisy colour by `albedo + 1e-3` when demodulation was enabled during training.
4. Concatenate demodulated colour + normal + depth according to the checkpoint config.
5. Replicate-pad to the U-Net stride.
6. Run the network, crop to the original size, multiply back by albedo, and clamp negative values.
7. Write half-float linear EXR.

## Timing contract

Timing excludes file I/O, uses warm-up iterations, synchronizes the device before/after every timed call, and reports median/min/max milliseconds. CUDA runs use fp16. CPU/MPS fallbacks are fp32 and are explicitly marked in `timing.json`.

Targets from the PDD:

- median denoise time under 20 ms at 512x512 on the RTX 4070 Ti SUPER,
- inference VRAM under 2 GB.

The smoke timing currently committed in `results/smoke_e6/inference_timing_summary.json` is CPU fp32 at 64x64 and is not an acceptance measurement.
