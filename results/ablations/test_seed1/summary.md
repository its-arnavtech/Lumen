# Evaluation

Data `C:\Lumen\data\v1_lean`, split `test`, commit `36f2094e2736` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 19.19 (15.52-21.86) | 0.182 | 0.2900 | 0.0 | 1.0 |
| a1_colour_normal | 60 | 0 | 32.88 (30.27-34.49) | 0.903 | 0.0738 | 32.8 | 33.9 |
| a1_colour_normal_depth | 60 | 0 | 30.55 (28.98-32.01) | 0.884 | 0.1772 | 34.2 | 35.3 |
| a1_colour_only | 60 | 0 | 32.81 (30.84-34.20) | 0.899 | 0.1019 | 19.6 | 20.7 |
| a2_demod_off | 60 | 0 | 30.64 (29.64-31.58) | 0.871 | 0.1373 | 32.8 | 33.9 |
| a3_gradient_off | 60 | 0 | 33.03 (31.25-34.34) | 0.904 | 0.0748 | 16.1 | 17.1 |
| a4_width16 | 60 | 0 | 32.88 (31.01-34.09) | 0.902 | 0.0867 | 6.4 | 7.4 |
| a4_width48 | 60 | 0 | 32.80 (30.37-34.31) | 0.902 | 0.0829 | 23.8 | 24.8 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
