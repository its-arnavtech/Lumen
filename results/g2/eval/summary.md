# Evaluation

Data `data\g2_heldout`, split `test`, commit `d42b214fef7f` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 10 | 0 | 16.63 (15.54-18.04) | 0.105 | 0.2232 | 0.0 | 1.9 |
| atrous | 10 | 0 | 28.51 (26.66-29.64) | 0.930 | 0.1945 | 10972.0 | 10973.9 |
| unet_v1 | 10 | 0 | 31.54 (30.23-32.97) | 0.947 | 0.0615 | 7.8 | 9.6 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
