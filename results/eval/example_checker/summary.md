# Evaluation

Data `/tmp/tune_checker`, split `all frames`, commit `807789b691a5`, CPU Intel(R) Xeon(R) Processor @ 2.10GHz, GPU none detected.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 6 | 0 | 16.67 (16.06-17.09) | 0.339 | 0.1305 | 0.0 | 36.2 |
| atrous | 6 | 0 | 31.57 (29.22-33.17) | 0.946 | 0.0652 | 615.5 | 651.7 |
| bilateral | 6 | 0 | 24.47 (23.56-24.88) | 0.660 | 0.0568 | 324.1 | 360.3 |
| gaussian | 6 | 0 | 24.51 (23.63-24.92) | 0.660 | 0.0564 | 5.7 | 41.9 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
