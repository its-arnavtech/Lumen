# Gate G3: code and results freeze (end of week 5)

After G3, week 6 is for the report and the demo only (PDD §9). Tick every box,
then record the outcome, the date and who signed off in `DECISIONS.md`.

## Automated (`python tools/g3_check.py`)

- [ ] A clean clone builds and every ctest suite passes (CPU-only build too: `-DLUMEN_CUDA=OFF`)
- [ ] Every result CSV under `results/` names a commit that exists and was measured on a clean tree (NFR-6)
- [ ] Every golden case has an image in `tests/golden/`, and `golden` / `golden_gpu` pass (§12)
- [ ] Every module directory has a README; README, ENVIRONMENT and the design docs exist (NFR-5)

## Manual

- [ ] `ENVIRONMENT.md` target-machine column filled from `tools/capture_env.py` on the RTX 4070 Ti SUPER
- [ ] PoC E2-E4, the benchmark sweep (#33) and the denoiser results re-run on the target machine at frozen commits
- [ ] Every number in the report traces to a CSV row (file + commit); no estimates in the results log
- [ ] Golden-image changes since G1 are each explained in their PR
- [ ] Dataset manifests, `report.json` and `SHA256SUMS` committed for every dataset used in the report
- [ ] Trained weights, config and the command that reproduces the reported metrics are published (#41)
- [ ] Open issues are either closed or explicitly moved out of scope (stretch items dropped per R7)
- [ ] Demo assets render from a clean clone (#40) and open in the replay viewer (#26)
- [ ] `main` is tagged (`g3-freeze`) and only report/demo fixes land afterwards

## Regenerating goldens

Goldens move only on purpose:

```
python tools/update_goldens.py   # re-renders tests/golden/*.exr with the host renderer
git diff --stat tests/golden     # every changed file needs a sentence in the PR
```

Tolerances (MAE as a fraction of the mean): host 0.2-0.5%, GPU 0.5-1%. The same
toolchain reproduces host goldens bit for bit; the tolerance absorbs other
compilers' math libraries and the GPU's FMA contraction.
