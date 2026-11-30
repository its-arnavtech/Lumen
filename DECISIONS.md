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

## Data contract v1 sign-off

Status: pending sign-off by Arnav, Vlad, and Tony. The schema is implemented at `schemas/manifest.schema.json` and documented in `docs/DATA_CONTRACT.md`.

## Gate log

No gate has passed yet. G1/G2 entries must include commit hash, data commit or dataset hash, raw result paths, and the go/adjust/no-go decision.

### Gate G2 pipeline run — 2026-11-30T04:50:25+00:00

- Commit: `c87eaed537b4e0eb5ff3273f43ffb989c80b8d79`
- Dataset: `build/synthetic_smoke`; checkpoint: `outputs/smoke_e6/checkpoints/best.pt`; split: `test`
- Status: **not_passed** (synthetic smoke only; not renderer evidence)
- Frames denoised: 4; pipeline complete: True
- Mean linear PSNR: noisy 11.094 dB, Lumen U-Net 10.729 dB, improvement -0.365 dB
- Raw results: `results/g2_smoke`
- Decision: no Could item is enabled by this pipeline run; any Could item threatening G2 remains dropped.
