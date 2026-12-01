# Gate G2: end-to-end denoise of a held-out scene (#31)

One run of `lumen-e2e-heldout` renders, validates, denoises and evaluates, with no manual step:

```
python -m lumen.e2e data/g2_heldout models/v1_lean.lwt --output results/g2 --split test \
    --renderer-command "python tools/make_dataset.py --config configs/datasets/g2_heldout.json --out {output}" \
    --record-decision
```

* **Scene:** `held_out` (`scenes/held_out.json`), which the model never saw in training.
  10 fresh views along its orbit, with seeds (base 900000) and camera positions that differ from
  dataset v1's test split. 512x512, 1 spp noisy, 16-spp guides, 2048-spp references.
  Rendered on the GPU in 0.4 min (`renderer_stdout.txt`).
* **Validation:** the data contract passes (`validation.json`).
* **Denoiser:** `models/v1_lean.lwt` (dataset v1 model), PyTorch fp16 path.
* **Pipeline status:** pass. The entry is in `DECISIONS.md`, recorded at commit `d42b214` plus the
  validator fix in the same PR. That fix lets a held-out-only dataset have empty train/val splits.

## Results (10 frames, seed 0)

From the runner (`g2_result.json`): linear PSNR, noisy 13.11 dB -> U-Net 24.52 dB (**+11.41 dB**).

From the evaluation harness, with the a-trous baseline added (`eval/summary.md`):

| Method | PSNR gamma | SSIM gamma | RMSE linear |
| --- | --- | --- | --- |
| noisy 1 spp | 16.63 | 0.105 | 0.223 |
| a-trous | 28.51 | 0.930 | 0.195 |
| **Lumen U-Net (v1)** | **31.54** | **0.947** | **0.062** |

Timings in `eval/` were taken while the ablation runs were training on the same GPU and CPU, so
they are not representative. For clean timings see `results/eval/v1_lean_test/` (5.1 ms CUDA,
7.5 ms PyTorch at 512x512). Development laptop, RTX 4060 Laptop GPU.

The runner's "pass" means the end-to-end pipeline ran on renderer output. Signing off Gate G2 is
the team's decision.
