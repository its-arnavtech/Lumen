# E7: end-to-end latency and effective speedup (H6, issue #20)

20261202-221628, commit `91622bdf`, scene scenes/held_out.json at 512x512, reference 2048 spp.

Device: NVIDIA GeForce RTX 4060 Laptop GPU; t(1 spp) is the render kernel time (CUDA events, synchronized, median of 20 after one warm-up), excluding scene upload and the copy back to the host.

## Plain render quality against the reference

| spp | PSNR gamma (dB) | PSNR linear (dB) | SSIM gamma | RMSE linear | break-even t(denoise) (ms) |
|---:|---:|---:|---:|---:|---:|
| 1 | 17.22 | 12.39 | 0.1094 | 0.24009 | 0.00 |
| 2 | 20.11 | 15.76 | 0.1881 | 0.16297 | 0.77 |
| 4 | 23.01 | 18.12 | 0.2980 | 0.12416 | 2.32 |
| 8 | 25.49 | 21.06 | 0.4266 | 0.08853 | 5.40 |
| 16 | 27.65 | 23.88 | 0.5574 | 0.06396 | 11.58 |
| 32 | 29.91 | 26.98 | 0.6786 | 0.04479 | 23.93 |
| 64 | 32.28 | 29.60 | 0.7727 | 0.03310 | 48.64 |
| 128 | 34.70 | 32.61 | 0.8431 | 0.02341 | 98.04 |
| 256 | 37.16 | 35.52 | 0.8941 | 0.01674 | 196.86 |

t(1 spp) = 0.772 ms (min 0.765, max 0.777), 1623.8 Mrays/s. The last column is (N - 1) x t(1 spp): the largest denoise time at which a denoiser that matches an N-spp render still has an effective speedup of at least 1; H6 also needs t(denoise) < 20 ms.

![PSNR vs spp](psnr_vs_spp.svg)

## H6

Denoiser `unet_cuda` on device `NVIDIA GeForce RTX 4060 Laptop GPU`, t(denoise) = 6.480 ms (synchronized); denoised 1-spp psnr_gamma = 31.49 dB (SSIM gamma 0.9631).

N = 64 spp (smallest rendered spp that reaches the denoised PSNR); interpolated N = 50.8.

**Effective speedup = 6.81x** (interpolated N: 5.41x) = N x 0.772 / (0.772 + 6.480).

H6 (t(denoise) < 20 ms and speedup > 1): **PASS**.

## Reproduce

`python tools/run_e7.py` on a machine with the GPU build (`cmake -DLUMEN_CUDA=ON`), clean tree, then commit `results/e7/`. Seeds: noisy 1000, AOV 2022, reference 2023; one noisy seed, so the spp ladder is nested (each image contains the samples of the one before).

Environment: NVIDIA GeForce RTX 4060 Laptop GPU, driver 610.74, CUDA runtime 13.3, Intel(R) Core(TM) Ultra 9 185H, Windows 11 (10.0.26300).
