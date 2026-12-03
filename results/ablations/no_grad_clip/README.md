# A1-A4 ablations (FR-14)

> **Superseded.** These runs trained without gradient clipping, and three of the seven seed-1 runs
> diverged. They are kept as the evidence for clipping (D13). The current study is in
> [`results/ablations/`](../README.md). The `--seeds 0 1` command below no longer reproduces this
> table, because the configs now clip at 1.0.

Each variant trained 40 epochs on dataset v1 lean (`configs/ablations/`) with training seeds 0, 1, then scored by `tools/evaluate.py` on the remodulated output of noisy seed 0. `test` is `gallery` + `held_out` (60 frames, never trained or selected on); `val` is `checker` (60 frames, also used to pick `best.pt`). `python tools/run_ablations.py --seeds 0 1` reproduces it.

PSNR columns list one value per training seed, then the mean over seeds and its difference from the baseline. "Consistent" counts the (split, training seed) pairs in which the variant beat the baseline trained with the same seed. † marks a run whose training diverged (see the incidents below the table); means and comparisons that include one measure the divergence as much as the variant.

| Ablation | Variant | Change | Parameters | test PSNR per seed | test PSNR mean | test SSIM | test RMSE linear | val PSNR mean | Consistent | Denoise ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 inputs | a1_colour_only | colour only | 1,946,947 | 33.35 / 32.81 † | 33.08 (+1.34) | 0.9020 | 0.0903 | 33.43 (+1.09) | 4/4 better | 8.59 |
| A1 inputs | a1_colour_normal | colour + normal | 1,947,811 | 33.26 / 32.88 | 33.07 (+1.32) | 0.9040 | 0.0718 | 32.52 (+0.17) | 4/4 better | 8.24 |
| A1-A4 baseline | a1_colour_normal_depth | colour + normal + depth, demodulated, gradient loss, width 32 | 1,948,099 | 32.93 / 30.55 † | 31.74 | 0.8933 | 0.1259 | 32.35 |  | 8.60 |
| A2 demodulation | a2_demod_off | no albedo demodulation | 1,948,099 | 32.62 / 30.64 † | 31.63 (-0.11) | 0.8835 | 0.1211 | 27.29 (-5.05) | 1/4 better | 7.73 |
| A3 loss | a3_gradient_off | no gradient loss term | 1,948,099 | 32.93 / 33.03 | 32.98 (+1.24) | 0.9040 | 0.0751 | 32.77 (+0.43) | 3/4 better | 8.13 |
| A4 width | a4_width16 | base width 16 | 487,907 | 32.79 / 32.88 | 32.84 (+1.10) | 0.9013 | 0.0867 | 33.63 (+1.29) | 3/4 better | 6.37 |
| A4 width | a4_width48 | base width 48 | 4,380,579 | 32.91 / 32.80 | 32.85 (+1.11) | 0.9031 | 0.0776 | 32.38 (+0.04) | 2/4 better | 16.82 |
| - | noisy 1 spp | input | | | 19.19 | 0.1817 | 0.2900 | 16.36 |  | |

`a2_demod_on`, `a3_gradient_on`, `a4_width32` are the baseline configuration and share its row. Denoise ms is the synchronized PyTorch fp16 time at 512x512 (per-frame medians, averaged over the split), from the fastest of the variant's inference passes; the others ran while the laptop had other load.

Per-frame rows, per-scene summaries and charts: `results/ablations/<split>_seed<N>/`. Development laptop (RTX 4060 Laptop GPU); not the PDD target GPU.

Training incidents (from each run's `validation_log.csv`; `best.pt` is the best epoch, so a run that recovered is still scored):

* `a1_colour_only` seed 1: validation PSNR fell from 34.1 to 16.0 dB at epoch 1, back by epoch 5 (5 AMP-skipped steps in the run).
* `a1_colour_normal_depth` seed 1: validation PSNR fell from 33.4 to 30.3 dB at epoch 1, back by epoch 3; fell from 34.5 to 27.8 dB at epoch 10, back by epoch 28 (5 AMP-skipped steps in the run).
* `a2_demod_off` seed 1: validation PSNR fell from 27.2 to NaN at epoch 3 and never came back, so `best.pt` is epoch 2 (166 AMP-skipped steps in the run).

## Reading the results

Written by hand from the table above and the per-split summaries; `--report-only` keeps this section.

**Unstable training is the largest effect in this study.** Three of the seven seed-1 runs diverged
(see the incidents above); none of the seed-0 runs did. The two lowest test scores in the table both
come from diverged runs:

* the seed-1 baseline, 30.55 dB, which lost epochs 10-28 to a divergence;
* seed-1 `a2_demod_off`, 30.64 dB, which went NaN at epoch 3 and is scored from its epoch-2 checkpoint.

A divergence costs 2.0 to 2.4 dB on test, more than any design choice below. The seed-1 baseline
pulls the baseline mean down, so most of the +1.1 to +1.3 dB mean differences in the table come
from that one run. Compare against the seed-0 baseline instead, which trained stably (32.93 dB test).

The cause is that the training loop has no gradient clipping. One oversized Adam step at learning
rate 1e-3 moves the weights to where fp16 activations overflow. The shipped `v1_lean` model (200
epochs, seed 0) never dropped more than 1 dB, so it is not affected, but any retraining is at risk
until training clips gradients.

**Among stable runs, A1, A3 and A4 move test PSNR by 0.5 dB or less.** The ten runs of those
variants that trained without diverging all score 32.79-33.35 dB on test, and the two seeds of one
variant differ by up to 0.4 dB. On gamma PSNR none of these choices can be told apart from seed
noise. Linear RMSE counts the bright HDR regions that gamma PSNR clips, and it does separate some:

* A1: colour only has the highest linear RMSE of the three input sets: 0.079 and 0.102, against
  0.070 and 0.074 for colour + normal. The normal input helps in bright regions even though gamma
  PSNR does not show it. Adding depth to colour + normal shows no gain: 0.075 for the one stable
  baseline run.
* A4: width 16 has higher linear RMSE on both seeds (0.087 and 0.087) than width 32 (0.075) or width
  48 (0.072 and 0.083). In exchange it denoises 26% faster (6.4 vs 8.6 ms) with a quarter of the
  parameters. That is a speed/quality trade, not a free win.
* A3: removing the gradient loss changes nothing measurable: 32.93 and 33.03 dB against 32.93, and
  linear RMSE 0.076 and 0.075 against 0.075. The gradient term targets edge sharpness, which these
  metrics barely capture; a visual comparison would settle it.

**A2: albedo demodulation matters on textured surfaces.** Both seed-0 runs trained stably. Without
demodulation:

* on the textured validation scene (`checker`), PSNR drops 4.0 dB (28.53 vs 32.57) and linear RMSE
  rises 1.7x;
* on the test scenes, PSNR drops only 0.3 dB, but linear RMSE rises 40% (0.105 vs 0.075).

The seed-1 run without demodulation is the only diverged run that never recovered. That is one data
point suggesting the variant is also harder to train.

**What the study supports:** keep albedo demodulation (D6) and the normal input. At 40 epochs, the
depth input, the gradient loss, and width 32 against 48 cannot be told apart from seed noise. Width
16 gives up about 15% linear RMSE for 26% speed.

Before changing the model on the strength of A1, A3 or A4, add gradient clipping and rerun the
study. Once training is stable, a third seed would show whether the 0.3-0.5 dB gaps are real.

Limits: 40 epochs (the shipped model trained for 200), two training seeds, one noisy seed per frame,
and no visual or perceptual check. Timings are from the development laptop, which throttled and
slept during parts of the run; the table uses each variant's fastest pass.
