# Evaluation

Data `C:\Lumen\data\v1_lean`, split `val`, commit `913dc3175db0`, CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 16.36 (14.96-17.24) | 0.219 | 0.1385 | 0.0 | 0.5 |
| a1_colour_normal | 60 | 420 | 32.68 (30.43-37.87) | 0.885 | 0.0188 | 8.2 | 8.8 |
| a1_colour_normal_depth | 60 | 420 | 32.57 (30.39-37.55) | 0.885 | 0.0193 | 8.6 | 9.1 |
| a1_colour_only | 60 | 420 | 33.18 (30.78-37.76) | 0.895 | 0.0183 | 8.6 | 9.1 |
| a2_demod_off | 60 | 420 | 28.53 (27.74-29.09) | 0.849 | 0.0324 | 7.7 | 8.3 |
| a3_gradient_off | 60 | 420 | 33.14 (30.70-37.79) | 0.896 | 0.0184 | 8.1 | 8.7 |
| a4_width16 | 60 | 420 | 33.62 (30.99-37.65) | 0.900 | 0.0179 | 6.4 | 6.9 |
| a4_width48 | 60 | 420 | 32.35 (29.77-37.92) | 0.882 | 0.0197 | 16.8 | 17.4 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
