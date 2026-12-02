# Evaluation

Data `C:\Lumen\data\v1_lean`, split `val`, commit `36f2094e2736` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 16.36 (14.97-17.23) | 0.219 | 0.1376 | 0.0 | 0.5 |
| a1_colour_normal | 60 | 0 | 32.36 (30.03-37.86) | 0.883 | 0.0197 | 11.7 | 12.3 |
| a1_colour_normal_depth | 60 | 0 | 32.12 (30.13-34.50) | 0.889 | 0.0271 | 12.9 | 13.4 |
| a1_colour_only | 60 | 0 | 33.69 (31.22-37.02) | 0.901 | 0.0181 | 19.5 | 20.1 |
| a2_demod_off | 60 | 0 | 26.06 (25.31-26.55) | 0.816 | 0.0483 | 12.2 | 12.7 |
| a3_gradient_off | 60 | 0 | 32.41 (30.07-38.05) | 0.881 | 0.0195 | 13.3 | 13.8 |
| a4_width16 | 60 | 0 | 33.64 (31.11-37.69) | 0.902 | 0.0178 | 6.5 | 7.0 |
| a4_width48 | 60 | 0 | 32.41 (29.83-37.83) | 0.881 | 0.0198 | 23.8 | 24.3 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
