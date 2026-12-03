# E7: end-to-end latency and effective speedup (H6, issue #20)

20261202-221426, commit `4117b82e`, scene s2_mirror_glass at 512x512, reference 2048 spp.

Device: NVIDIA GeForce RTX 4060 Laptop GPU; t(1 spp) is the render kernel time (CUDA events, synchronized, median of 20 after one warm-up), excluding scene upload and the copy back to the host.

## Plain render quality against the reference

| spp | PSNR gamma (dB) | PSNR linear (dB) | SSIM gamma | RMSE linear | break-even t(denoise) (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 17.35 | 7.06 | 0.4711 | 0.44363 | 0.00 |
| 2 | 19.79 | 10.03 | 0.5491 | 0.31528 | 0.30 |
| 4 | 21.76 | 12.87 | 0.6252 | 0.22727 | 0.89 |
| 8 | 23.28 | 15.94 | 0.6884 | 0.15960 | 2.08 |
| 16 | 25.06 | 18.93 | 0.7388 | 0.11317 | 4.46 |
| 32 | 27.22 | 21.74 | 0.7922 | 0.08189 | 9.21 |
| 64 | 29.72 | 24.68 | 0.8423 | 0.05833 | 18.71 |
| 128 | 32.37 | 27.58 | 0.8866 | 0.04179 | 37.72 |
| 256 | 34.94 | 30.22 | 0.9227 | 0.03082 | 75.73 |

t(1 spp) = 0.297 ms (min 0.293, max 0.368), 2630.9 Mrays/s. The last column is (N - 1) x t(1 spp): the largest denoise time at which a denoiser that matches an N-spp render still has an effective speedup of at least 1; H6 also needs t(denoise) < 20 ms.

![PSNR vs spp](psnr_vs_spp.svg)

## H6

Denoiser `unet_cuda` on device `NVIDIA GeForce RTX 4060 Laptop GPU`, t(denoise) = 6.475 ms (synchronized); denoised 1-spp psnr_gamma = 28.82 dB (SSIM gamma 0.8973).

N = 64 spp (smallest rendered spp that reaches the denoised PSNR); interpolated N = 49.8.

**Effective speedup = 2.81x** (interpolated N: 2.18x) = N x 0.297 / (0.297 + 6.475).

H6 (t(denoise) < 20 ms and speedup > 1): **PASS**.

## Reproduce

`python tools/run_e7.py` on a machine with the GPU build (`cmake -DLUMEN_CUDA=ON`), clean tree, then commit `results/e7/`. Seeds: noisy 1000, AOV 2022, reference 2023; one noisy seed, so the spp ladder is nested (each image contains the samples of the one before).

Environment: NVIDIA GeForce RTX 4060 Laptop GPU, driver 610.74, CUDA runtime 13.3, Intel(R) Core(TM) Ultra 9 185H, Windows 11 (10.0.26300).
