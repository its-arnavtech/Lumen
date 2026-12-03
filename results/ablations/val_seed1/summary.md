# Evaluation

Data `data\v1_lean`, split `val`, commit `4ca9499be7a1` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 16.36 (14.97-17.23) | 0.219 | 0.1376 | 0.0 | 0.5 |
| a1_colour_normal | 60 | 0 | 32.48 (30.34-37.80) | 0.882 | 0.0196 | 7.4 | 8.0 |
| a1_colour_normal_depth | 60 | 0 | 32.73 (30.41-37.67) | 0.887 | 0.0192 | 7.7 | 8.2 |
| a1_colour_only | 60 | 0 | 32.56 (30.10-37.69) | 0.885 | 0.0195 | 7.1 | 7.6 |
| a2_demod_off | 60 | 0 | 26.06 (25.31-26.55) | 0.816 | 0.0483 | 7.5 | 8.1 |
| a3_gradient_off | 60 | 0 | 32.00 (29.72-37.96) | 0.877 | 0.0208 | 7.2 | 7.8 |
| a4_width16 | 60 | 0 | 33.68 (31.09-37.71) | 0.900 | 0.0177 | 5.0 | 5.6 |
| a4_width48 | 60 | 0 | 31.51 (29.76-34.07) | 0.880 | 0.0252 | 16.3 | 16.8 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
