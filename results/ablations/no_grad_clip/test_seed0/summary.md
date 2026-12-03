# Evaluation

Data `C:\Lumen\data\v1_lean`, split `test`, commit `36f2094e2736` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 19.19 (15.52-21.86) | 0.182 | 0.2900 | 0.0 | 1.0 |
| a1_colour_normal | 60 | 0 | 33.26 (30.81-34.71) | 0.905 | 0.0697 | 15.6 | 16.6 |
| a1_colour_normal_depth | 60 | 0 | 32.93 (30.22-34.77) | 0.903 | 0.0747 | 17.0 | 18.1 |
| a1_colour_only | 60 | 0 | 33.35 (31.48-34.65) | 0.905 | 0.0787 | 13.8 | 14.8 |
| a2_demod_off | 60 | 0 | 32.62 (31.14-33.67) | 0.896 | 0.1049 | 16.5 | 17.6 |
| a3_gradient_off | 60 | 0 | 32.93 (30.59-34.33) | 0.904 | 0.0755 | 14.1 | 15.2 |
| a4_width16 | 60 | 0 | 32.79 (30.33-34.40) | 0.900 | 0.0868 | 7.2 | 8.2 |
| a4_width48 | 60 | 0 | 32.91 (30.30-34.32) | 0.904 | 0.0723 | 37.6 | 38.7 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
