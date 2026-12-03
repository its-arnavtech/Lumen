# A1-A4 ablations (FR-14)

Each variant trained 40 epochs on dataset v1 lean (`configs/ablations/`) with training seeds 0, 1, then scored by `tools/evaluate.py` on the remodulated output of noisy seed 0. `test` is `gallery` + `held_out` (60 frames, never trained or selected on); `val` is `checker` (60 frames, also used to pick `best.pt`). `python tools/run_ablations.py --seeds 0 1` reproduces it.

PSNR columns list one value per training seed, then the mean over seeds and its difference from the baseline. "Consistent" counts the (split, training seed) pairs in which the variant beat the baseline trained with the same seed. † marks a run whose training diverged (see the incidents below the table); means and comparisons that include one measure the divergence as much as the variant.

| Ablation | Variant | Change | Parameters | test PSNR per seed | test PSNR mean | test SSIM | test RMSE linear | val PSNR mean | Consistent | Denoise ms |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 inputs | a1_colour_only | colour only | 1,946,947 | 33.60 / 33.29 | 33.45 (+0.54) | 0.9048 | 0.0766 | 32.84 (-0.14) | 2/4 better | 7.08 |
| A1 inputs | a1_colour_normal | colour + normal | 1,947,811 | 33.02 / 32.64 | 32.83 (-0.07) | 0.9028 | 0.0864 | 32.35 (-0.62) | 1/4 better | 7.25 |
| A1-A4 baseline | a1_colour_normal_depth | colour + normal + depth, demodulated, gradient loss, width 32 | 1,948,099 | 32.98 / 32.83 | 32.91 | 0.9020 | 0.0853 | 32.97 |  | 7.28 |
| A2 demodulation | a2_demod_off | no albedo demodulation | 1,948,099 | 32.91 / 30.64 † | 31.77 (-1.13) | 0.8845 | 0.1057 | 27.52 (-5.45) | 0/4 better | 7.34 |
| A3 loss | a3_gradient_off | no gradient loss term | 1,948,099 | 32.88 / 33.13 | 33.00 (+0.10) | 0.9039 | 0.0774 | 32.17 (-0.80) | 1/4 better | 7.22 |
| A4 width | a4_width16 | base width 16 | 487,907 | 32.79 / 32.94 | 32.87 (-0.04) | 0.9011 | 0.0892 | 33.65 (+0.68) | 3/4 better | 4.21 |
| A4 width | a4_width48 | base width 48 | 4,380,579 | 32.96 / 30.13 † | 31.54 (-1.36) | 0.8906 | 0.1263 | 31.91 (-1.06) | 0/4 better | 16.00 |
| - | noisy 1 spp | input | | | 19.19 | 0.1817 | 0.2900 | 16.36 |  | |

`a2_demod_on`, `a3_gradient_on`, `a4_width32` are the baseline configuration and share its row. Denoise ms is the synchronized PyTorch fp16 time at 512x512 (per-frame medians, averaged over the split), from the fastest of the variant's inference passes; the others ran while the laptop had other load.

Per-frame rows, per-scene summaries and charts: `results/ablations/<split>_seed<N>/`. Development laptop (RTX 4060 Laptop GPU); not the PDD target GPU.

Training clips the gradient norm at 1 (`grad_clip_norm`, DECISIONS.md D13). Across the 14 runs, a mean 0.10% of steps were clipped; the most in any one epoch was 11.1% (`a2_demod_off` seed 1).

Training incidents (from each run's `validation_log.csv`; `best.pt` is the best epoch, so a run that recovered is still scored):

* `a2_demod_off` seed 1: validation PSNR fell from 27.2 to NaN at epoch 3 and never came back, so `best.pt` is epoch 2 (166 AMP-skipped steps in the run).
* `a4_width48` seed 1: validation PSNR fell from 34.1 to NaN at epoch 3 and never came back, so `best.pt` is epoch 1 (166 AMP-skipped steps in the run).

## Reading the results

Written by hand from the table above and the per-split summaries; `--report-only` keeps this section.
The same study without gradient clipping is in [`no_grad_clip/`](no_grad_clip/README.md).

**Training stability.** Gradient clipping fixed the divergences caused by gradient spikes, but not
a second failure: fp16 overflow.

* Fixed: `a1_colour_only` seed 1 collapsed to 16 dB at epoch 1 without the clip; with it, the run
  trains smoothly.
* Contained: the seed-1 baseline still meets a gradient spike at epoch 1 (norm 61), but it now
  dips 2.7 dB and recovers in one epoch, where before it lost 18 epochs.
* Not fixed: two seed-1 runs, `a2_demod_off` and `a4_width48`, collapse at epoch 3 with or without
  the clip.

The width-48 checkpoint shows the mechanism. Its weights stay finite and small (largest 0.3), and
it runs fine in fp32, but its activations have grown past the fp16 maximum (65504). Under fp16
autocast every forward pass then overflows, the AMP scaler skips every step (166 halvings take its
scale to zero), and the run never moves again. Gradient clipping cannot prevent this: Adam
normalises its step size whatever the gradient norm. The usual fix is bf16 autocast, which has
fp32's range and runs on the same tensor cores. The no-demodulation variant collapsed in both
studies, which is one more reason to keep demodulation (D6).

**What the stable runs show** (12 of 14). The two seeds of one variant differ by up to 0.4 dB on
test, so smaller gaps are noise.

* A2, demodulation: on the textured validation scene, removing it costs 4.2 dB (28.98 vs
  33.22 dB, seed 0), the same as without clipping (4.0 dB). On the test scenes, gamma PSNR ties.
  Keep D6.
* A4, width 16: ties the baseline on test (32.79 and 32.94 dB, against 32.98 and 32.83), and beats
  it on validation for both seeds (+0.40 and +0.95 dB). It denoises 42% faster (4.2 vs 7.3 ms at
  512x512) with a quarter of the parameters. The unclipped study gave the same picture, so this is
  the most practical result: a width-16 model is worth training for the real-time path.
* A4, width 48: no gain anywhere, for 2.2x the denoise time. Its seed-1 run is one of the two fp16
  collapses.
* A1, inputs: colour only scored about 0.5 dB above the baseline on test for both seeds (33.60 and
  33.29 dB), but 0.1-0.2 dB below it on validation. Colour + normal is within noise of the baseline
  on test and lower on validation. The guide buffers show no measurable gain on gamma PSNR at 40
  epochs.
* A3, gradient loss: no consistent effect. Removing it ties on test and is 0.7-0.9 dB lower on
  validation here, but the unclipped study saw the opposite on validation.
* Linear RMSE: the same variant's two seeds differ by up to 0.025 (baseline: 0.095 vs 0.075). The
  RMSE pattern the unclipped study reported for colour only and width 16 does not reproduce, so it
  was noise.

**What the study supports:** keep demodulation (D6) and gradient clipping (D13). Train width 16 as
the fast model. Switch training to bf16 autocast before more long runs. The A1 and A3 choices
cannot be told apart from seed noise at 40 epochs.

Limits: 40 epochs (the shipped model trained for 200), two training seeds, one noisy seed per
frame, and no visual or perceptual check. The colour-only seed-0 run was interrupted at epoch 31
when the laptop shut down, and resumed from its checkpoint. Timings are from the development laptop
on AC power, using each variant's fastest pass.
