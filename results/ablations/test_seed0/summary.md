# Evaluation

Data `data\v1_lean`, split `test`, commit `4ca9499be7a1` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 60 | 0 | 19.19 (15.52-21.86) | 0.182 | 0.2900 | 0.0 | 1.0 |
| a1_colour_normal | 60 | 0 | 33.02 (30.53-34.70) | 0.904 | 0.0739 | 7.4 | 8.4 |
| a1_colour_normal_depth | 60 | 0 | 32.98 (30.43-34.26) | 0.903 | 0.0951 | 8.7 | 9.8 |
| a1_colour_only | 60 | 0 | 33.60 (31.51-35.16) | 0.906 | 0.0765 | 11.8 | 12.8 |
| a2_demod_off | 60 | 0 | 32.91 (31.25-33.97) | 0.898 | 0.0741 | 7.5 | 8.5 |
| a3_gradient_off | 60 | 0 | 32.88 (30.15-34.23) | 0.904 | 0.0789 | 7.7 | 8.7 |
| a4_width16 | 60 | 0 | 32.79 (30.33-34.40) | 0.900 | 0.0868 | 4.3 | 5.4 |
| a4_width48 | 60 | 0 | 32.96 (30.31-34.59) | 0.904 | 0.0673 | 17.1 | 18.1 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
