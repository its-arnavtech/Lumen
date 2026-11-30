# PoC E1: white furnace and RMSE-vs-spp (H1)

Run 20261130-140358 at commit `815d7549a2d5`, back end `cpu`, CPU Intel(R) Xeon(R) Processor @ 2.10GHz (2 logical cores), GPU none detected.

Development machine, not the PDD target GPU: the correctness verdict does not depend on the hardware, but re-run on the target machine before entering it in the results log (#21).

## Verdict: H1 **PASS**

## A. White furnace (S0)

S0 at 128x128, 1024 spp, seed 1. Target: mean within 1% of 1.0.

| Quantity | Value |
| --- | --- |
| Mean pixel value (all pixels, RGB) | 1.000000 |
| Deviation from 1.0 | -0.0000% |
| Mean per channel (R, G, B) | 1.000000, 1.000000, 1.000000 |
| Mean over the 6668 sphere pixels | 1.000000 |
| Pixel min / max | 0.999023 / 1.000000 |
| Result | **PASS** |

## B. RMSE vs spp (S1)

S1 at 128x128; reference = one 4096-spp render with its own seed; each row is 4 independent seeds (the RMSE is the root of the mean MSE). Linear radiance, all pixels and channels.

| spp | RMSE | min-max over seeds | RMSE minus reference noise |
| --- | --- | --- | --- |
| 1 | 0.31068 | 0.29474-0.33091 | 0.31065 |
| 4 | 0.14462 | 0.13696-0.15811 | 0.14456 |
| 16 | 0.07618 | 0.06226-0.08574 | 0.07608 |
| 64 | 0.03971 | 0.03370-0.04514 | 0.03952 |
| 256 | 0.02084 | 0.02003-0.02164 | 0.02046 |

Reference noise (RMSE of one 4096-spp render against the truth, from two independent renders): 0.00397.

- **Fitted slope of log10 RMSE vs log10 spp: -0.483** (standard error 0.010, 5 points); target [-0.6, -0.4]: **PASS**.
- Supplementary (not the criterion): with the reference's own noise removed the slope is -0.486 (standard error 0.009).

![RMSE vs spp](rmse_vs_spp.svg)

![S1 at 1, 4, 16, 64, 256 spp and the reference](s1_spp_ladder.png)

## Notes

- Images pass through half-float EXR files (relative step 2^-11, about 5e-4 at radiance 1); that is well below the RMSE values above and unbiased for the furnace mean.
- Every S0 pixel is within 9.8e-04 of 1.0, i.e. within the image format's resolution: with albedo 1 and a uniform environment the estimator has no variance on this scene, so part A tests energy conservation and normalisation, not noise; part B tests convergence.
- This run used the `cpu` back end only. The GPU back end was not exercised; run `python tools/run_e1.py --backend gpu` on a CUDA machine.
- RMSE is of unclamped linear radiance, so single fireflies at low spp are included; that is intended (the metric sees them).
- Raw rows: `furnace_latest.csv`, `rmse_latest.csv` (each row carries the commit hash and environment block).
- If this fails, nothing downstream is trusted until it is fixed (issue #11).

Reproduce: `python tools/run_e1.py --backend cpu`.

