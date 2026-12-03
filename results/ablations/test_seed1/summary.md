# Evaluation

Data `data\v1_lean`, split `test`, commit `4ca9499be7a1` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 19.19 (15.52-21.86) | 0.182 | 0.2900 | 0.0 | 1.0 |
| a1_colour_normal | 60 | 0 | 32.64 (30.62-33.64) | 0.902 | 0.0989 | 7.6 | 8.6 |
| a1_colour_normal_depth | 60 | 0 | 32.83 (30.26-34.37) | 0.901 | 0.0754 | 7.3 | 8.3 |
| a1_colour_only | 60 | 0 | 33.29 (31.45-34.60) | 0.904 | 0.0766 | 7.4 | 8.4 |
| a2_demod_off | 60 | 0 | 30.64 (29.64-31.58) | 0.871 | 0.1373 | 7.3 | 8.4 |
| a3_gradient_off | 60 | 0 | 33.13 (30.71-34.53) | 0.904 | 0.0759 | 7.3 | 8.4 |
| a4_width16 | 60 | 0 | 32.94 (30.95-34.24) | 0.902 | 0.0917 | 4.2 | 5.3 |
| a4_width48 | 60 | 0 | 30.13 (28.64-31.66) | 0.877 | 0.1853 | 16.0 | 17.1 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
