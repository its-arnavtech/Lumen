# PoC results log (Gate G1, issue #21)

Every PoC hypothesis (`Lumen_Proof_of_Concept.docx`, section 3), measured with the committed drivers.
Hardware: the **development laptop** (RTX 4060 Laptop GPU, driver 610.74, CUDA 13.5, Intel Core Ultra 9
185H, 22 threads). The PDD target GPU (RTX 4070 Ti SUPER) was not available. Correctness verdicts
(H1, H2, H4, H5) do not depend on the GPU model. The speed numbers (H3, H6) would only get better on
the target, but must be re-measured there before they go into the report.

| ID | Hypothesis | Pass criterion | Measured | Verdict | Evidence |
| --- | --- | --- | --- | --- | --- |
| H1 | The path tracer is correct | furnace mean within 1% of 1.0; RMSE-vs-spp slope in [-0.6, -0.4] | furnace 1.000000; slope -0.483 +/- 0.010, on the CPU back end and the GPU back end | **PASS** | `results/e1/`, `results/e1_gpu/` |
| H2 | CPU and GPU agree | MAE < 1% of mean (S1), < 2% (S2) | S1 0.0001%, S2 0.0085% | **PASS** | `results/e2/` |
| H3 | The GPU is much faster | >= 10x over the CPU (all threads) at 512x512 | 28.4x over 22 CPU threads (S2, 64 spp: GPU 10.7 ms vs 303 ms); 290x over one thread | **PASS** | `results/e3/` |
| H4 | The BVH scales | identical hits; >= 50x faster at 100k triangles | 100% identical; 537x (CPU), GPU 35 ns/ray at 100k | **PASS** | `results/e4/` |
| H5 | A small U-Net denoises 1 spp | held-out views: >= +8 dB over noisy and SSIM above a-trous; unseen scene: >= +5 dB, no catastrophic artifacts | held-out views 33.49 dB vs 19.25 noisy (**+14.2 dB**), SSIM 0.944 vs a-trous 0.858; unseen S4 31.82 vs 18.01 (**+13.8 dB**), no catastrophic artifacts (mirror reflections soft, see image) | **PASS** | `results/e6/` |
| H6 | Denoise-after-1-spp is worth it | denoise < 20 ms at 512x512; effective speedup > 1 | t(denoise) 5.85 ms (CUDA kernels; PyTorch 7.29 ms); denoised 1 spp matches 128 spp; effective speedup **6.17x** (3.09x with interpolated N) | **PASS** | `results/e7_poc_toy/` |

**Recommendation for the G1 review: go.** H1 to H6 all pass, so the PoC decision table says "go: start the
full dataset as planned". The decision itself belongs to the team review (#21), and the target-machine
re-run of E3 and E7 is still owed. The PoC led to three adjustments, applied before dataset v1 and logged in
`DECISIONS.md` (D9-D11): log-space colour encoding, depth normalisation, and a firefly clamp of 64.

## E5: toy dataset and loader (#16)

* `data/poc_toy` rendered by `tools/make_dataset.py` on the GPU: 135 frames (S1, S2 x 60 views, S4 x 15),
  256x256, 8 seeds x 1 spp, 2048-spp references, 0.013 GPU-hours, 1.9 min wall clock.
* `lumen-validate-dataset data/poc_toy`: **valid**, 1620 EXR files (shapes, half dtype, NaN/Inf, ranges).
* `lumen-convert-dataset`: 90 train / 30 val / 15 test frames.
* Loader throughput (128x128 crops, batch 16, training encodings): 190 crops/s with 0 workers, 691 with 4,
  983 with 8 (Windows: 18-37 s one-off worker start-up, now timed separately). Training on the toy set ran at
  about 30 iterations/s (480 crops/s) with 4 workers, about 48% mean GPU utilisation, so the loader is the
  limit at 4 workers. The full configs use 8.

## E6: toy denoiser vs baselines (#17)

Training: S1 + S2 views 0-44 (90 frames x 8 seeds), 128x128 crops, batch 16, 120 epochs, AMP, about
5 minutes per run. Validation = held-out views 45-59 of S1/S2; test = the unseen scene S4. Scores from
`tools/evaluate.py` (gamma PSNR / SSIM on the tonemapped image, linear RMSE), seed 0.

| Method | Held-out views PSNR | SSIM | RMSE lin. | Unseen S4 PSNR | SSIM | RMSE lin. | ms / frame (256x256) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| noisy 1 spp | 19.25 | 0.439 | 0.287 | 18.01 | 0.186 | 0.145 | 0 |
| Gaussian | 25.33 | 0.696 | 0.154 | 25.87 | 0.549 | 0.070 | 21 (CPU) |
| joint bilateral | 25.23 | 0.692 | 0.157 | 25.83 | 0.547 | 0.070 | 493 (CPU) |
| a-trous | 25.86 | 0.858 | 0.270 | 30.41 | 0.922 | 0.110 | 722 (CPU) |
| U-Net A: original encodings | 33.01 | 0.929 | 0.209 | 31.79 | 0.923 | 0.089 | 4.3 |
| U-Net B: + log1p colour, depth / max | 33.57 | 0.944 | 0.208 | 31.91 | 0.933 | 0.082 | 2.8 |
| **U-Net C: B + firefly clamp 64** | 33.49 | 0.944 | **0.085** | 31.82 | 0.932 | 0.084 | 3.0 |

C is the chosen configuration. B and C score the same on gamma PSNR, but clamping at 10 (A, B) also cut
the light sources (13-17 in these scenes) out of the training targets, which shows in linear RMSE.

![unseen S4: noisy, a-trous, U-Net C, reference](../docs/images/e6_s4_unseen_noisy_atrous_unet_ref.png)

Run A first trained with the original loss and did not learn at all. `clamp_min(x, 0) ** 0.2` has an
infinite derivative at 0, so every non-positive output produced NaN gradients and AMP skipped every step.
See D10 in `DECISIONS.md`.

## E7: end-to-end latency and effective speedup (#20)

S2 at 512x512 on the GPU back end. t(1 spp) = 0.296 ms (median of 20, CUDA events), 2,635 Mrays/s.
The PoC toy model C (trained at 256x256 on S1+S2) on the 1-spp frame and 16-spp guides:

| Denoiser | t(denoise) | denoised PSNR | N (rendered) | N (interpolated) | Effective speedup | H6 |
| --- | --- | --- | --- | --- | --- | --- |
| CUDA kernels (`lumen_denoise`) | 5.85 ms | 29.74 dB | 128 | 64.3 | 6.17x (3.09x) | PASS |
| PyTorch fp16 (`lumen-infer`) | 7.29 ms | 29.74 dB | 128 | 64.3 | 5.01x (2.52x) | PASS |

Effective speedup = N x t(1 spp) / (t(1 spp) + t(denoise)).

Final model (RQ4): `models/v1_lean.lwt` (dataset v1, CUDA kernels) at 512x512, same protocol, clean tree
([`results/e7/`](e7/summary.md)). S2 is not a dataset v1 scene; `held_out` is a test scene the model never saw.

| Scene | t(1 spp) | t(denoise) | denoised PSNR | N (rendered) | N (interpolated) | Effective speedup |
| --- | --- | --- | --- | --- | --- | --- |
| S2 mirror + glass | 0.30 ms | 6.48 ms | 28.82 dB | 64 | 49.8 | 2.81x (2.18x) |
| `held_out` (test) | 0.77 ms | 6.48 ms | 31.49 dB | 64 | 50.8 | 6.81x (5.41x) |
| `demo` | 0.63 ms | 6.48 ms | 31.50 dB | 128 | 94.0 | 11.32x (8.31x) |

The PoC toy model scored higher on S2 (6.17x) because it was trained on S2's own views.
