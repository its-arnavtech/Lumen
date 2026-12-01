# A1-A4 ablations (FR-14)

Each variant trained 40 epochs on dataset v1 lean (`configs/ablations/`), scored on the validation split (`checker`, 60 frames, seed 0) by `tools/evaluate.py` on the remodulated output. `python tools/run_ablations.py` reproduces it.

| Ablation | Variant | Change | Parameters | PSNR gamma (dB) | SSIM gamma | RMSE linear | Denoise ms (512x512) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 inputs | a1_colour_only | colour only | 1,946,947 | 33.18 (+0.61) | 0.8949 | 0.0183 | 8.59 |
| A1 inputs | a1_colour_normal | colour + normal | 1,947,811 | 32.68 (+0.10) | 0.8855 | 0.0188 | 8.24 |
| A1-A4 baseline | a1_colour_normal_depth | colour + normal + depth, demodulated, gradient loss, width 32 | 1,948,099 | 32.57 | 0.8846 | 0.0193 | 8.60 |
| A2 demodulation | a2_demod_off | no albedo demodulation | 1,948,099 | 28.53 (-4.04) | 0.8488 | 0.0324 | 7.73 |
| A3 loss | a3_gradient_off | no gradient loss term | 1,948,099 | 33.14 (+0.56) | 0.8955 | 0.0184 | 8.13 |
| A4 width | a4_width16 | base width 16 | 487,907 | 33.62 (+1.05) | 0.9001 | 0.0179 | 6.41 |
| A4 width | a4_width48 | base width 48 | 4,380,579 | 32.35 (-0.22) | 0.8817 | 0.0197 | 16.82 |
| - | noisy 1 spp | input | | 16.36 | 0.2189 | 0.1385 | |

`a2_demod_on`, `a3_gradient_on`, `a4_width32` are the baseline configuration and share its row.

Per-frame rows, charts and the environment block: `results/ablations/evaluation.csv`, `summary.csv`, `*.svg`. Development laptop (RTX 4060 Laptop GPU); not the PDD target GPU.

## Reading the results

Written by hand from the table above; `--report-only` keeps this section.

**A2 is the one clear result.** Without albedo demodulation the denoiser loses 4.0 dB PSNR and
0.036 SSIM, and linear RMSE rises by 1.7x. This supports D6. The validation scene is a textured
checker scene, which is where demodulation should matter most, so the size of the gap depends on
the scene.

**A1, A3 and A4 differences are 1 dB or less and are not established by this run.** On this split:

* A1: colour only scored 0.6 dB above the full input set (colour + normal + depth). The PoC (E6, D9)
  found that the depth input helped on an unseen scene, so the guide buffers stay until the test
  split agrees.
* A3: without the gradient loss PSNR rose by 0.56 dB. The gradient term targets edge sharpness,
  which PSNR and SSIM barely measure; judging it needs a visual comparison.
* A4: width 16 was best on all three metrics (+1.05 dB), with a quarter of the parameters and a
  25% shorter denoise (6.4 vs 8.6 ms). Width 48 was 0.2 dB worse and twice as slow. All widths had
  the same 40-epoch budget, so the wider networks may simply be less converged.

Limits of this run: one validation scene (`checker`), one training seed per variant, 40 epochs
(the shipped `v1_lean` model trained for 200), and `best.pt` was chosen by validation PSNR on the
same split, which flatters every variant equally. Before the shipped model changes (for example to
width 16), the variants should be scored on the test split (`gallery`, `held_out`) and trained
with a second seed.
