# Assigned-issue completion matrix

This file separates implemented software from acceptance evidence that still requires missing renderer output, owner sign-off, or the NVIDIA target host. It exists to prevent smoke results being overstated. Updated 2026-12-02 after dataset v1, the final model, Gate G2 and the ablations.

| Issue | Software status | Acceptance status |
| --- | --- | --- |
| #5 Python workspace, CI, templates, decisions | Implemented; local editable install, pytest, ruff, CMake/ctest pass | GitHub Actions green only after push/PR |
| #6 Data contract, schema, validator, fixture | Implemented with positive/negative tests | Owner sign-off still pending in `DECISIONS.md` |
| #7 Loader/converter | Implemented; bit-exact fixture round-trip and throughput benchmark | Real loader bottleneck check requires PoC E6 GPU run |
| #8 Toy U-Net/loss/metrics/training | Implemented; architecture, overfit, dummy/training tests pass | Complete locally |
| #16 PoC E5 | Pipeline validated on fixture/synthetic smoke; results recorded | Done: renderer toy dataset `data/poc_toy`, loader benchmark ([POC_RESULTS.md](../results/POC_RESULTS.md) E5) |
| #17 PoC E6 | Training/comparison software implemented; smoke result recorded | Done: H5 pass, +14.2 dB on held-out views ([POC_RESULTS.md](../results/POC_RESULTS.md) E6) |
| #23 GPU job queue | Implemented and tested: ordering, failure continuation, logs, dirty-tree refusal | Complete locally |
| #24 Training pipeline | Implemented: configs, resume test, validation logs, AMP/channels-last, seeds, GPU monitoring hooks, gradient clipping, optional GPU crop loader | Done on the RTX 4060 Laptop (resume after interruptions exercised in the ablation runs); target GPU not available |
| #28 Inference | Implemented: demod/remod, padding, fp16 CUDA path, synchronized timing, EXR layout | Done: 5.1 ms (CUDA kernels) and 7.5 ms (PyTorch fp16) at 512x512 on the RTX 4060 Laptop ([results/eval/v1_lean_test](../results/eval/v1_lean_test/summary.md)) |
| #29 Full training | Full configs implemented | Done: `models/v1_lean.lwt`, 200 epochs on dataset v1 lean ([MODEL_CARD.md](MODEL_CARD.md)) |
| #30 OIDN | Adapter/evaluation integration implemented; unavailable state explicit | Not run: no OIDN binary installed |
| #31 Gate G2 | Orchestrated command chain implemented | Done: pass on 10 fresh `held_out` views ([results/g2](../results/g2/README.md)) |
| #36 A1-A4 ablations | Configs, queue generation, runner, collation/report implemented | Done: 7 variants x 2 seeds, val and test splits ([results/ablations](../results/ablations/README.md)) |
| #41 Final model/card/reproducibility | Model card, configs, scripts | Done: weights in `models/`, [MODEL_CARD.md](MODEL_CARD.md), one-command pipeline `tools/run_denoiser_pipeline.py` |
