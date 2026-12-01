# Assigned-issue completion matrix

This file separates implemented software from acceptance evidence that still requires missing renderer output, owner sign-off, or the NVIDIA target host. It exists to prevent smoke results being overstated.

| Issue | Software status | Acceptance status |
| --- | --- | --- |
| #5 Python workspace, CI, templates, decisions | Implemented; local editable install, pytest, ruff, CMake/ctest pass | GitHub Actions green only after push/PR |
| #6 Data contract, schema, validator, fixture | Implemented with positive/negative tests | Owner sign-off still pending in `DECISIONS.md` |
| #7 Loader/converter | Implemented; bit-exact fixture round-trip and throughput benchmark | Real loader bottleneck check requires PoC E6 GPU run |
| #8 Toy U-Net/loss/metrics/training | Implemented; architecture, overfit, dummy/training tests pass | Complete locally |
| #16 PoC E5 | Pipeline validated on fixture/synthetic smoke; results recorded | Renderer toy dataset absent, so PoC pass not claimed |
| #17 PoC E6 | Training/comparison software implemented; smoke result recorded | H5 not assessed; renderer dataset and GPU absent |
| #23 GPU job queue | Implemented and tested: ordering, failure continuation, logs, dirty-tree refusal | Complete locally |
| #24 Training pipeline | Implemented: configs, resume test, validation logs, AMP/channels-last, seeds, GPU monitoring hooks | CUDA VRAM/interruption acceptance requires target GPU |
| #28 Inference | Implemented: demod/remod, padding, fp16 CUDA path, synchronized timing, EXR layout | 512x512/20ms/2GB target requires target GPU |
| #29 Full training | Full configs implemented | Cannot run without dataset v1 and target GPU |
| #30 OIDN | Adapter/evaluation integration implemented; unavailable state explicit | OIDN binary and target GPU absent |
| #31 Gate G2 | Orchestrated command chain implemented; smoke logged as not passed | Real G2 requires renderer-backed held-out scene |
| #36 A1-A4 ablations | Configs, queue generation, runner, collation/report implemented | Short GPU runs not possible here |
| #41 Final model/card/reproducibility | Model card, configs, scripts, smoke metrics documented | No final weights/metrics; requires #29/#36 and release asset/LFS |
