# Evaluation

Data `data\poc_toy`, split `val`, commit `fcf03091cc09` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 30 | 0 | 19.25 (17.48-20.32) | 0.439 | 0.2872 | 0.0 | 0.5 |
| atrous | 30 | 210 | 25.86 (21.47-28.77) | 0.858 | 0.2695 | 722.0 | 722.5 |
| bilateral | 30 | 210 | 25.23 (23.30-26.67) | 0.692 | 0.1570 | 492.9 | 493.4 |
| gaussian | 30 | 210 | 25.33 (23.52-26.64) | 0.696 | 0.1536 | 21.0 | 21.4 |
| unet_A | 30 | 210 | 33.01 (29.54-36.83) | 0.929 | 0.2094 | 4.3 | 4.7 |
| unet_B | 30 | 210 | 33.57 (29.62-37.69) | 0.944 | 0.2075 | 2.8 | 3.2 |
| unet_B_cuda | 30 | 210 | 33.57 (29.63-37.69) | 0.944 | 0.2073 | 3.7 | 4.1 |
| unet_C | 30 | 210 | 33.49 (29.53-37.57) | 0.944 | 0.0854 | 3.0 | 3.4 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
