# Evaluation harness (FR-11, #25)

One command scores every method on a split and writes CSV and charts:

```
python tools/evaluate.py --data data/v1 --split test --methods-root results/denoised --out results/eval/v1
python tools/evaluate.py --data DATA --methods unet=results/unet oidn=results/oidn --out OUT --no-noisy
```

A **method** is a directory laid out `<root>/<scene>/<frame:04d>/denoised_s<k>.exr` (half-float EXR, linear). The
classical baselines ([BASELINES.md](BASELINES.md)) write that layout; so can the U-Net's inference script and OIDN.
Every sub-directory of `--methods-root` that holds such files is one method; `--methods name=path` adds others. The raw
noisy renders are always scored as the method `noisy` (the "do nothing" row). `--split` selects scenes and frame ranges
from the dataset's `manifest.json` (`frames` may be a count or a list of ids, so both manifest styles work); without
it every frame directory is used. `--scenes`, `--frames A:B` and `--seeds` narrow further.

## Metrics ([`tools/lumen_metrics.py`](../tools/lumen_metrics.py))

| Column | Definition |
| --- | --- |
| `rmse_linear`, `psnr_linear`, `ssim_linear` | on linear radiance as stored (unclamped, so fireflies count); PSNR and SSIM peak 1.0 |
| `rmse_gamma`, `psnr_gamma`, `ssim_gamma` | after clamping to [0, 1] and encoding with gamma 2.2 (the "tonemapped" images) |

PSNR is capped at 100 dB for identical images. SSIM is Wang et al. 2004 (11x11 Gaussian window, sigma 1.5,
K1 0.01, K2 0.03, valid region, mean over channels). The metric tests check identical images, a constant offset
(20 dB for 0.1), the closed form for two constant images, and the vectorised SSIM against a brute-force window loop.

## Outputs

| File | Content |
| --- | --- |
| `evaluation.csv` | one row per (method, scene, frame, seed): metrics, runtime columns, `status` (`ok`, `missing`, `shape_mismatch`), and the environment block (`commit`, `dirty`, `gpu`, `driver`, `cuda_toolkit`, `cpu`, `logical_cores`, `os`) |
| `summary.csv` | per method with scene `all`, and per method and scene: mean, min, max over frames of every metric (seeds are averaged within a frame first), mean runtimes, frames scored and images missing |
| `summary.md` | the headline table and the charts |
| `psnr_gamma.svg`, `ssim_gamma.svg`, `rmse_linear.svg`, `runtime.svg` | bars at the mean with min-max whiskers over frames; runtime is on a log axis |

Missing or wrongly sized outputs are rows with a status, never silently dropped, and are counted in the summary.

## Runtime columns

- `render_ms_per_noisy` = (`render_ms` - `reference_ms`) / number of noisy seeds, from the frame's `frame.json`: one noisy
  render plus its share of the AOV pass, as timed on the machine that rendered the dataset. It is derived from two measured
  numbers, because the dataset driver records the whole frame's render time rather than one render's.
- `denoise_ms` = `median_ms` from the method's per-frame `timing.json` (empty if the method wrote none; 0 for `noisy`).
  The file also carries `device` and `synchronized`; a GPU method must time with a device synchronization before reading the
  clock, and the harness records the flag it was given but cannot check it.
- `end_to_end_ms` = `render_ms_per_noisy` + `denoise_ms` when both exist (PoC E7 uses the real end-to-end path instead).

## Example

`results/eval/example_checker/` is the harness run on the six `checker` frames used to tune the baselines (256x256, 2 noisy
seeds each) with the three classical baselines: a demonstration of the output, **not a result**: those are the tuning
frames, rendered on the CPU back end on the 2-vCPU dev sandbox, and the baselines were tuned on them. Reproduce with the
commands in [BASELINES.md](BASELINES.md) followed by `tools/baselines.py run` and `tools/evaluate.py`.

## Interop notes

The output layout and the `timing.json` keys (`median_ms`, `device`) match what `python/src/lumen/infer.py` writes in
PR #58, and the metric column names match its `evaluate.py`. That PR's `evaluate.py` and `run_baselines.py` read
`manifest["frames"][scene]` as a list of ids and use one filename per method (`denoised_s0.exr`); the manifest written by
`tools/make_dataset.py` stores a frame count there. This harness accepts both. The two implementations overlap; this one
adds runtime columns, the environment block, charts and per-scene summaries, and needs no PyTorch.
