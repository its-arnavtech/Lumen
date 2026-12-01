# Evaluation

Data `C:\Lumen\data\v1_lean`, split `test`, commit `b3290d9de59b`, CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 19.19 (15.51-21.84) | 0.182 | 0.2874 | 0.0 | 1.0 |
| atrous | 60 | 420 | 29.73 (26.68-31.30) | 0.887 | 0.2711 | 3339.0 | 3340.0 |
| bilateral | 60 | 420 | 25.19 (23.93-26.23) | 0.521 | 0.1346 | 2006.3 | 2007.4 |
| gaussian | 60 | 420 | 25.20 (23.94-26.20) | 0.523 | 0.1338 | 63.8 | 64.8 |
| unet_cuda | 60 | 420 | 32.82 (30.00-34.41) | 0.904 | 0.0752 | 5.1 | 6.1 |
| unet_torch | 60 | 420 | 32.82 (30.00-34.41) | 0.904 | 0.0752 | 7.5 | 8.5 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
