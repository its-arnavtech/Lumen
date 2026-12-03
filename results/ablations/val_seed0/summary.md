# Evaluation

Data `data\v1_lean`, split `val`, commit `4ca9499be7a1` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 16.36 (14.97-17.23) | 0.219 | 0.1376 | 0.0 | 0.5 |
| a1_colour_normal | 60 | 0 | 32.22 (29.80-37.85) | 0.880 | 0.0200 | 7.3 | 7.8 |
| a1_colour_normal_depth | 60 | 0 | 33.22 (30.73-37.91) | 0.894 | 0.0181 | 8.5 | 9.0 |
| a1_colour_only | 60 | 0 | 33.11 (30.73-37.58) | 0.895 | 0.0183 | 10.0 | 10.5 |
| a2_demod_off | 60 | 0 | 28.98 (28.14-29.56) | 0.881 | 0.0306 | 8.0 | 8.5 |
| a3_gradient_off | 60 | 0 | 32.35 (29.96-37.81) | 0.878 | 0.0197 | 7.6 | 8.1 |
| a4_width16 | 60 | 0 | 33.62 (30.99-37.65) | 0.900 | 0.0179 | 5.1 | 5.6 |
| a4_width48 | 60 | 0 | 32.31 (29.56-38.09) | 0.878 | 0.0197 | 16.3 | 16.9 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
