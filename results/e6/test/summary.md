# Evaluation

Data `data\poc_toy`, split `test`, commit `fcf03091cc09` (dirty tree), CPU Intel(R) Core(TM) Ultra 9 185H, GPU NVIDIA GeForce RTX 4060 Laptop GPU.

Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then encode with gamma 2.2; linear = unclamped radiance.

| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy | 15 | 0 | 18.01 (17.26-18.27) | 0.186 | 0.1445 | 0.0 | 0.5 |
| atrous | 15 | 105 | 30.41 (29.50-31.15) | 0.922 | 0.1104 | 1497.0 | 1497.5 |
| bilateral | 15 | 105 | 25.83 (25.45-26.18) | 0.547 | 0.0703 | 1066.3 | 1066.8 |
| gaussian | 15 | 105 | 25.87 (25.32-26.24) | 0.549 | 0.0695 | 40.7 | 41.2 |
| unet_A | 15 | 105 | 31.79 (30.89-32.27) | 0.923 | 0.0892 | 3.3 | 3.8 |
| unet_B | 15 | 105 | 31.91 (30.56-32.39) | 0.933 | 0.0816 | 3.0 | 3.5 |
| unet_B_cuda | 15 | 105 | 31.90 (30.56-32.39) | 0.933 | 0.0816 | 3.3 | 3.8 |
| unet_C | 15 | 105 | 31.82 (30.88-32.18) | 0.932 | 0.0841 | 2.9 | 3.4 |

Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.

![psnr_gamma.svg](psnr_gamma.svg)
![ssim_gamma.svg](ssim_gamma.svg)
![rmse_linear.svg](rmse_linear.svg)
![runtime.svg](runtime.svg)

Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); `end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.
