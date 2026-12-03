# E7: end-to-end latency and effective speedup (H6, issue #20)

20261202-221533, commit `4117b82e`, scene demo at 512x512, reference 2048 spp.

Device: NVIDIA GeForce RTX 4060 Laptop GPU; t(1 spp) is the render kernel time (CUDA events, synchronized, median of 20 after one warm-up), excluding scene upload and the copy back to the host.

## Plain render quality against the reference

| spp | PSNR gamma (dB) | PSNR linear (dB) | SSIM gamma | RMSE linear | break-even t(denoise) (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 16.07 | 10.31 | 0.1240 | 0.30499 | 0.00 |
| 2 | 19.03 | 13.43 | 0.2021 | 0.21312 | 0.63 |
| 4 | 21.57 | 16.59 | 0.3045 | 0.14801 | 1.89 |
| 8 | 23.53 | 19.45 | 0.4099 | 0.10652 | 4.40 |
| 16 | 25.53 | 22.42 | 0.5087 | 0.07565 | 9.44 |
| 32 | 27.75 | 25.46 | 0.6036 | 0.05336 | 19.50 |
| 64 | 30.10 | 28.29 | 0.6958 | 0.03850 | 39.63 |
| 128 | 32.62 | 31.13 | 0.7820 | 0.02775 | 79.88 |
| 256 | 35.19 | 34.07 | 0.8532 | 0.01979 | 160.40 |

t(1 spp) = 0.629 ms (min 0.621, max 0.657), 1726.9 Mrays/s. The last column is (N - 1) x t(1 spp): the largest denoise time at which a denoiser that matches an N-spp render still has an effective speedup of at least 1; H6 also needs t(denoise) < 20 ms.

![PSNR vs spp](psnr_vs_spp.svg)

## H6

Denoiser `unet_cuda` on device `NVIDIA GeForce RTX 4060 Laptop GPU`, t(denoise) = 6.481 ms (synchronized); denoised 1-spp psnr_gamma = 31.50 dB (SSIM gamma 0.9338).

N = 128 spp (smallest rendered spp that reaches the denoised PSNR); interpolated N = 94.0.

**Effective speedup = 11.32x** (interpolated N: 8.31x) = N x 0.629 / (0.629 + 6.481).

H6 (t(denoise) < 20 ms and speedup > 1): **PASS**.

## Reproduce

`python tools/run_e7.py` on a machine with the GPU build (`cmake -DLUMEN_CUDA=ON`), clean tree, then commit `results/e7/`. Seeds: noisy 1000, AOV 2022, reference 2023; one noisy seed, so the spp ladder is nested (each image contains the samples of the one before).

Environment: NVIDIA GeForce RTX 4060 Laptop GPU, driver 610.74, CUDA runtime 13.3, Intel(R) Core(TM) Ultra 9 185H, Windows 11 (10.0.26300).
