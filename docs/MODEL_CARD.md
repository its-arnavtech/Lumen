# Lumen U-Net model card

## Status

**No final renderer-trained model exists yet.** The only local artifact produced so far is a tiny CPU smoke checkpoint used to verify the software path. It must not be presented as the final denoiser.

## Intended final model

- Architecture: 4-level U-Net, 3x3 convolutions, 2x2 max pooling, nearest-neighbour upsampling, skip connections, LeakyReLU 0.1.
- Parameters: target range 1-4 million for base width 32.
- Inputs: demodulated noisy colour (3), camera-space normal (3), linear depth (1).
- Output: clean demodulated colour (3), multiplied by albedo after the network.
- Precision: fp16 CUDA inference; fp32 CPU/MPS fallback.
- Training loss: L1 on power-0.2 compressed colour plus optional gradient L1.

## Training data

Final model data must come from the renderer-generated dataset v1 contract:

- train: four designed scenes,
- validation: one validation scene,
- test: two held-out scenes,
- eight noisy 1-spp seeds per frame,
- one converged reference per frame,
- exact split and renderer commit in `manifest.json`.

The committed smoke results use procedural synthetic data. That data is not Monte Carlo renderer output and is only a software regression test.

## Metrics to reproduce

Run these commands from a clean clone:

```bash
lumen-validate-dataset data/dataset_v1
lumen-convert-dataset data/dataset_v1 data/memmaps/dataset_v1 --force
lumen-train configs/train/full.yaml
lumen-infer outputs/full_v1/checkpoints/best.pt data/dataset_v1 --split test --output results/denoised --device cuda
lumen-evaluate data/dataset_v1 --split test --methods lumen_unet=results/denoised \
  --output results/final_per_frame.csv --summary-output results/final_summary.csv
```

Report mean/min/max linear and gamma PSNR, SSIM, RMSE, synchronized inference latency at 512x512, peak inference VRAM, peak training VRAM, wall time, GPU-hours, seed, hardware, driver, and commit hash.

## Current smoke numbers (not final)

- Parameters: 122,419 (reduced width 8 CPU smoke model)
- Device: CPU fp32
- Best validation PSNR: 4.971 dB on compressed validation batches after only two tiny epochs
- Held-out synthetic test PSNR: noisy 11.094 dB, smoke U-Net 10.729 dB
- Interpretation: software path executes; quality hypothesis H5 is **not evaluated** and certainly not passed

## Known limits

- Single-frame only; no temporal consistency.
- Trained only on project scenes unless external data is explicitly added.
- Albedo demodulation can amplify noise where albedo is near zero; epsilon bias is documented.
- Mirror/glass use albedo 1.0 by contract, so the network still has to infer view-dependent transport noise.
- Firefly clamping biases very bright transport.
- No final quality, runtime, or generalization claim exists until renderer-backed dataset v1 training and held-out evaluation complete.
