# Lumen decision log

This file records gate outcomes and interface-changing decisions. Each entry names the decision, why it was made, and who signed off.

## Seed decisions from PDD section 5.4

| ID | Decision | Rationale | Alternative considered |
| --- | --- | --- | --- |
| D1 | Path tracing, not Whitted-style ray tracing | Denoising needs Monte Carlo noise; also more realistic | Whitted ray tracer |
| D2 | One shared core compiled for CPU and GPU | Parity by construction, half the code | Two separate implementations |
| D3 | Own CUDA BVH traversal | Learning goal; full control for benchmarks | OptiX |
| D4 | Counter-based RNG | Identical streams on CPU and GPU; reproducible | Per-thread stateful RNG |
| D5 | Offline file pipeline first, live viewer later | Decouples owners, easy to test | Live in-process denoising from day one |
| D6 | Divide noisy colour by albedo before denoising, multiply back after | Removes texture detail from the noise problem | Denoise raw colour |
| D7 | Train on small crops, run on full frames | Fully convolutional network; cheaper training | Full-frame training |
| D8 | Single-frame U-Net first | Smaller, simpler, enough for stills | Recurrent denoiser |
| D9 | Network colour input and output in log space (`input_transform: log1p`), depth divided by the frame's largest depth (`depth_normalize`) | PoC E6: +0.56 dB / +0.015 SSIM on held-out views, +0.12 dB / +0.010 SSIM on the unseen scene; depth normalisation makes the input independent of scene scale | Linear HDR input and raw depth (the original design) |
| D10 | Loss compresses colour with an odd power curve `sign(x) * ((abs(x) + 0.01)^0.2 - 0.01^0.2)` | `clamp_min(x, 0) ** 0.2` has an infinite slope at 0: every non-positive output produced NaN gradients, so AMP skipped every step and training never moved | Keep the clamp and add an epsilon only for positive values (negative outputs would still get no gradient) |
| D11 | Firefly clamp 64 instead of 10 for inputs and targets | A clamp at 10 also cut the light sources (13-17) out of the training targets: linear RMSE 0.208 -> 0.085 on held-out views, gamma PSNR unchanged | No clamp (fireflies of several hundred destabilise training) |
| D12 | Native CUDA inference of the trained U-Net, in the renderer process, next to the PyTorch path | One binary renders and denoises with no Python at run time; makes the live viewer (FR-19) and in-process E7 timing possible. 5.85 ms vs 7.29 ms (PyTorch fp16) at 512x512 on the dev laptop | TensorRT or libtorch (large dependencies); PyTorch only |
| D13 | Clip the global gradient norm at 1.0 during training (`grad_clip_norm`), after AMP unscaling | Without it, 3 of 7 seed-1 ablation runs diverged and one went NaN for good, moving test PSNR by 2.0-2.4 dB, more than any ablated design choice (`results/ablations/no_grad_clip/`). The spike that started one divergence had norm 11 against a typical 0.2-0.3; with the clip, the same seed trains smoothly and only 0.8% of epoch-0 steps are clipped. In the clipped rerun the baseline seed-1 spike (norm 61) cost 2.7 dB for one epoch instead of 18 epochs. The clip does not stop a second failure: 2 of 7 seed-1 runs (no demodulation, width 48) still stopped at epoch 3 when activations outgrew the fp16 range and AMP skipped every step; bf16 autocast is the next fix (`results/ablations/README.md`). `models/v1_lean.lwt` predates the clip but never diverged | Learning-rate warmup (also addresses early spikes but not the later ones at epoch 10); lower learning rate (slower for every run) |

## Data contract v1 sign-off

Status: pending sign-off by Arnav, Vlad, and Tony. Amendment (2026-11-30, PR #71): the manifest schema also accepts the renderer's form (frame counts, per-split frame ranges in `splits`, `commit`), which is what `tools/make_dataset.py` writes; `lumen.manifest.split_frames()` resolves both forms. Needs the same three sign-offs. The schema is implemented at `schemas/manifest.schema.json` and documented in `docs/DATA_CONTRACT.md`.

## Gate log

### Gate G1 results, 2026-11-30 (decision pending the team review, #21)

- Results: `results/POC_RESULTS.md`. H1-H6 all pass on the development laptop (RTX 4060 Laptop GPU); E3 and E7 still to be re-measured on the RTX 4070 Ti SUPER.
- Adjustments applied before dataset v1: D9, D10, D11.
- Recommendation: go. Not signed off: the go / adjust / no-go decision is the team's.

Earlier: no gate had passed. G1/G2 entries must include commit hash, data commit or dataset hash, raw result paths, and the go/adjust/no-go decision.

### Gate G2 pipeline run — 2026-11-30T04:50:25+00:00

- Commit: `c87eaed537b4e0eb5ff3273f43ffb989c80b8d79`
- Dataset: `build/synthetic_smoke`; checkpoint: `outputs/smoke_e6/checkpoints/best.pt`; split: `test`
- Status: **not_passed** (synthetic smoke only; not renderer evidence)
- Frames denoised: 4; pipeline complete: True
- Mean linear PSNR: noisy 11.094 dB, Lumen U-Net 10.729 dB, improvement -0.365 dB
- Raw results: `results/g2_smoke`
- Decision: no Could item is enabled by this pipeline run; any Could item threatening G2 remains dropped.

### Gate G2 pipeline run — 2026-12-01T21:05:48+00:00

- Commit: `d42b214fef7f316a809d506b7cc6998c5c74678a`
- Dataset: `data\g2_heldout`; checkpoint: `models\v1_lean.lwt`; split: `test`
- Status: **pass** (renderer-backed dataset)
- Frames denoised: 10; pipeline complete: True
- Mean linear PSNR: noisy 13.107 dB, Lumen U-Net 24.521 dB, improvement 11.414 dB
- Raw results: `results\g2`
- Decision: no Could item is enabled by this pipeline run; any Could item threatening G2 remains dropped.
