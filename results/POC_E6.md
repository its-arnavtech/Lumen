# PoC E6 toy denoiser smoke results

## Status

H5: **not assessed**  
Reason: no renderer-generated toy dataset exists in this repository yet. The run below uses explicitly labelled procedural synthetic smoke data, two tiny CPU epochs, and a reduced-width network. It verifies execution only and must not be used as evidence for or against H5.

## Artifacts

- `summary.csv` / `per_frame.csv`: noisy, Gaussian, joint bilateral, à-trous, and smoke U-Net metrics
- `contact_sheet.png`: noisy / baselines / ours / reference comparison
- `training_curve.svg`: smoke training curve
- `validation_log.csv`: per-epoch validation log
- `training_summary.json`: parameter count, device, seed, commit
- `inference_timing_summary.json`: CPU fp32 64x64 timing

## Smoke table (linear mean over four synthetic test frames)

| Method | PSNR dB | SSIM |
| --- | ---: | ---: |
| noisy | 11.094 | 0.043 |
| Gaussian | 21.830 | 0.358 |
| joint bilateral | 12.373 | 0.104 |
| à-trous | 12.409 | 0.129 |
| smoke U-Net | 10.729 | 0.420 |

## Interpretation

The smoke U-Net is worse than noisy in PSNR and better in SSIM after only two tiny CPU epochs. No quality conclusion is drawn. H5 still requires the real PoC dataset: frames 1-45 of S1/S2 for training, frames 46-60 for held-out views, 15 frames of unseen S4, fp16 training, GPU utilization, peak VRAM, and comparison against final classical baseline implementations.
