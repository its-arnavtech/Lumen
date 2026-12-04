# results/

One folder per experiment (`e1/` ... `e7/`, `bench/`), one CSV per run.
Every CSV row carries the commit hash and the environment block from
`tools/capture_env.py` (PDD NFR-6). Only measured values go here, never
estimates (PoC §10).

`e1/summary.md` is the H1 entry (furnace mean and RMSE-vs-spp slope); `python tools/run_e1.py` regenerates it.
`e7/` is written by `python tools/run_e7.py` on the GPU machine (quality ladder, t(1 spp), H6; the denoiser part needs a trained model, see the script header). Nothing from a CPU-emulated CUDA build or `--backend cpu` is ever written there: the script refuses.

`figures/` holds the RQ1-RQ4 charts and tables for the report and slides. `python tools/make_figures.py` regenerates all of it from the CSVs above in one command (deterministic: unchanged CSVs give identical files). What is not yet measured is listed in `figures/README.md`; commit the figures together with the results they were drawn from.

Training runs and raw logs (copied from the untracked `outputs/` folder; the denoised EXRs, datasets and checkpoints stay out of git):

- `ablations/training/<run>/` and `ablations/no_grad_clip/training/<run>/`: each ablation run's resolved config, validation curve and training summary (two seeds, with and without gradient clipping); `ablations/logs/` holds the console logs of the runs and their evaluations.
- `clip_probe/`: the gradient clipping probe (clip norm 1 vs none, seed 1) behind DECISIONS.md D13.
- `loader_bench/`: the CPU vs GPU crop loader comparison (configs, curves, logs and `run.sh`).
- `e5/e5_loader_w*.json`: the per-worker loader measurements behind `poc_e5_loader_benchmark.json`.
- `e6/training/run_*_config.resolved.yaml`: the configs of PoC runs A, B and C.
- `denoiser_v1/logs/`: the dataset render, training and baseline logs of the v1 lean pipeline.
