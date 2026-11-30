# Classical baselines (FR-10, #19)

Three non-learned denoisers the U-Net is compared against. All are NumPy, run on the CPU, and live in
[`tools/baselines.py`](../tools/baselines.py).

```
python tools/baselines.py run --data data/v1 --split test --out results/denoised     # all three methods
python tools/baselines.py run --data DATA --out OUT --method atrous --scenes checker --frames 0:10 --seeds 0
python tools/baselines.py bench                                                      # runtime at 512x512
```

`run` reads any frame directory in the [data contract](DATASET.md) layout and writes
`OUT/<method>/<scene>/<frame:04d>/denoised_s<k>.exr` (half-float, linear) plus a `timing.json` per frame
(`median_ms` per image, device, commit). The evaluation harness (#25) and the replay viewer (#26) read that layout.
`--split` needs the dataset's `manifest.json`; without it, every frame directory found is used.

## Methods and parameters

| Method | What it does | Parameters (tuned values) |
| --- | --- | --- |
| `gaussian` | Separable Gaussian blur, kernel radius ceil(3 sigma). No guides. | `sigma` 0.75 |
| `bilateral` | Joint bilateral filter, 11x11 window: spatial Gaussian x normal weight x relative-depth weight. Normal and depth guide it; the noisy colour is not used. | `radius` 5 (fixed), `sigma_spatial` 0.75, `sigma_normal` 0.6, `sigma_depth` 0.1 |
| `atrous` | Edge-avoiding a-trous wavelet filter (Dammertz et al. 2010) on the albedo-demodulated image: B3 kernel, 5 levels with hole spacing 1, 2, 4, 8, 16. Edge-stopping on colour (strength halves per level), normal, relative depth and albedo. | `iterations` 5 (fixed), `sigma_colour` 4.0, `sigma_normal` 0.3, `sigma_depth` 0.05, `sigma_albedo` 1.2 |

Weights are Gaussians of the guide difference: normal `exp(-|dn|^2 / 2 sigma_normal^2)`, depth
`exp(-(dz / mean z)^2 / 2 sigma_depth^2)` (relative, so the background at depth 0 separates from any surface), albedo
`exp(-|da|^2 / 2 sigma_albedo^2)`. The defaults live in `PARAMS` in the module; the tuned values are in
[`tools/baseline_params.json`](../tools/baseline_params.json) and override them.

## Tuning

`tools/tune_baselines.py` does coordinate descent (each parameter tries x0.25, x0.5, x2, x4 of its current value, two
rounds) on mean gamma-space PSNR against the reference. It refuses frames of any scene other than the one named
(`--scene`, default `checker`, the validation scene of the Dataset v1 configs) and refuses the test scenes. `sigma_normal` and `sigma_depth` are capped at 0.6 and 0.1: without the cap the search
loosened the bilateral guides to 2.4 and 0.4 on this texture-dominated scene (24.54 dB), which is an unguided blur
in all but name. Every
evaluation is a row of `results/baselines/tuning_*.csv` with the commit hash and environment block.

What the tuning set was (a stand-in, because Dataset v1 is not rendered yet): six `checker` frames (indices 0, 10, ..., 50 of
a 60-frame orbit), 256x256, 1 spp noisy input, 512-spp reference, CPU back end on the 2-vCPU dev sandbox:

```
for i in 0 10 20 30 40 50; do build/apps/lumen_dataset --scene scenes/checker.json --name checker --out DATA \
  --frames $i:$((i+1)) --total-frames 60 --res 256x256 --seeds 2 --ref-spp 512 --base-seed 20000 --backend cpu; done
python tools/tune_baselines.py --data DATA --scene checker
```

| Method | Mean gamma PSNR, defaults | after tuning | noisy input |
| --- | --- | --- | --- |
| gaussian | 24.08 dB | 24.51 dB | 16.66 dB |
| bilateral | 22.09 dB | 24.46 dB | 16.66 dB |
| atrous | 28.91 dB | 31.52 dB | 16.66 dB |

Re-tune on the real validation split (`python tools/tune_baselines.py --data data/v1 ...` after rendering it) before
quoting numbers in the report; these were tuned on six frames and have not been checked on the test scenes.

Two things worth knowing when reading the table. The `checker` scene is dominated by albedo texture; the Gaussian and
the normal/depth bilateral filter cannot tell texture from noise, so the tuner shrank both to a small kernel (their
tuned gain is just about as good as no filtering of the texture allows). The a-trous filter divides by the albedo
first, so it can smooth the lighting across the texture, which is most of its lead.

## Runtime

`python tools/baselines.py bench` filters one 512x512 1-spp S1 frame (median of 5 after a warm-up) and writes
`results/baselines/runtime_*.csv` with the commit hash and environment block.

| Method | Median ms at 512x512 |
| --- | --- |
| gaussian | 16 |
| bilateral | 1,393 |
| atrous | 2,763 |

2-vCPU Xeon dev sandbox, single process, NumPy: these are not target-hardware numbers and say nothing about a
GPU implementation. The U-Net runtime target is 20 ms on the GPU (PDD), so the quality comparison, not the speed
comparison, is the point of these baselines.

## Tests

`tools/tests/test_baselines.py` (run under ctest as `python_tools`): constant images are fixed points; the Gaussian
kernel is normalised and symmetric and cuts white-noise variance as theory predicts; every method reduces the error of
a noisy two-region image; the guided filters keep a normal/depth edge that the Gaussian blurs; the a-trous filter keeps
albedo texture; the output layout and `timing.json` are what the harness reads.
