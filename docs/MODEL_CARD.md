# Lumen U-Net model card

`models/v1_lean.lwt`: the denoiser the renderer, `lumen_denoise`, `lumen_live` and the demo use.
`models/poc_toy.lwt` is the smaller proof-of-concept model (PoC E6, [results/POC_RESULTS.md](../results/POC_RESULTS.md)).

## Model

| | |
| --- | --- |
| Architecture | 4-level U-Net: 3x3 convolutions, 2x2 max pooling, nearest-neighbour upsampling, skip connections, LeakyReLU 0.1; channels 32, 64, 128, 256 |
| Parameters | 1,948,099 |
| Inputs (7 channels) | noisy colour divided by albedo (+1e-3) and `log1p`-encoded (3), camera-space normal (3), linear depth divided by the frame's maximum (1) |
| Output | clean demodulated colour (3), inverse-encoded and multiplied by albedo after the network |
| Inference | CUDA kernels with fp16 tensor cores (`lumen_denoise`, `lumen_render --denoise`, `lumen_live`); PyTorch fp16 (`lumen-infer`); a CPU reference in C++ ([DENOISER_NATIVE.md](DENOISER_NATIVE.md)) |
| Loss | 0.9 x L1 on power-0.2 compressed colour + 0.1 x L1 on its image gradients |

## Training

| | |
| --- | --- |
| Data | dataset v1 lean (`configs/datasets/v1_lean.json`, manifest commit `f1a2cb3a`): 512x512 frames, 8 noisy 1-spp renders per frame sharing one 16-spp AOV set, 2048-spp references |
| Splits | train: cornell, mirror_glass, studio, mesh_cluster (480 frames); validation: checker (60); test: gallery, held_out (60), never seen in training |
| Config | `configs/train/full.yaml` ([resolved copy](../results/denoiser_v1/config.resolved.yaml)): 128x128 crops, batch 16, AdamW lr 1e-3 with cosine decay, weight decay 1e-4, 200 epochs, fp16 AMP, channels-last, firefly clamp 64, colour scaling, flips and rotations, seed 0 |
| Hardware and cost | RTX 4060 Laptop GPU: 45 minutes wall time (0.75 GPU-hours), peak VRAM 0.43 GB, commit `b3290d9d` |
| Checkpoint | best validation PSNR, 37.17 dB at epoch 85 of 200 (validation crops; [log](../results/denoiser_v1/validation_log.csv)) |
| Gradient clipping | none: this model predates `grad_clip_norm` and its run never diverged (DECISIONS.md D13) |

## Results

Test split (gallery + held_out, 60 frames, 512x512, 1 spp; [results/eval/v1_lean_test](../results/eval/v1_lean_test/summary.md)):

| Method | PSNR gamma | SSIM gamma | RMSE linear | ms / frame |
| --- | --- | --- | --- | --- |
| noisy 1 spp | 19.19 | 0.182 | 0.287 | |
| Gaussian (CPU) | 25.20 | 0.523 | 0.134 | 64 |
| joint bilateral (CPU) | 25.19 | 0.521 | 0.135 | 2,006 |
| a-trous (CPU) | 29.73 | 0.887 | 0.271 | 3,339 |
| **v1_lean, CUDA kernels** | **32.82** | **0.904** | **0.075** | **5.1** |
| v1_lean, PyTorch fp16 | 32.82 | 0.904 | 0.075 | 7.5 |

That is +13.6 dB over the noisy input and +3.1 dB over the best classical filter, with higher SSIM than every
filter (PDD M5: at least +8 dB and SSIM above the best filter). 5.1 ms at 512x512 meets M6 (under 20 ms).

Effective speedup (RQ4, [results/e7](../results/e7/summary.md)): the denoised 1-spp frame matches a plain
render of 64 spp on the unseen `held_out` scene (6.8x faster end to end), 128 spp on `demo` (11.3x) and
64 spp on S2 (2.8x).

Ablations of the inputs, demodulation, loss and width: [results/ablations](../results/ablations/README.md).

## Reproduce

```bash
python tools/run_denoiser_pipeline.py   # render dataset v1 lean, validate, convert, train, export, denoise, evaluate
```

Each step resumes; the steps and their commands are listed at the top of `tools/run_denoiser_pipeline.py`.
Training alone: `lumen-train configs/train/full.yaml`; export: `lumen-export-weights <best.pt> models/v1_lean.lwt`.

## Known limits

- Single-frame only: no temporal consistency, so the denoised image can shimmer when the camera moves.
- Trained only on the project's seven scenes; no external data.
- Albedo demodulation can amplify noise where albedo is near zero (epsilon 1e-3).
- Mirror and glass use albedo 1 by contract, so the network infers their view-dependent transport from colour alone.
- The firefly clamp at 64 biases very bright transport during training.
- Measured on the development laptop (RTX 4060 Laptop GPU), not the PDD's RTX 4070 Ti SUPER.
- Not compared with Intel Open Image Denoise yet (FR-16, [OIDN.md](OIDN.md)).
