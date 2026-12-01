# results/

One folder per experiment (`e1/` ... `e7/`, `bench/`), one CSV per run.
Every CSV row carries the commit hash and the environment block from
`tools/capture_env.py` (PDD NFR-6). Only measured values go here, never
estimates (PoC §10).

`e1/summary.md` is the H1 entry (furnace mean and RMSE-vs-spp slope); `python tools/run_e1.py` regenerates it.
`e7/` is written by `python tools/run_e7.py` on the GPU machine (quality ladder, t(1 spp), H6; the denoiser part needs a trained model, see the script header). Nothing from a CPU-emulated CUDA build or `--backend cpu` is ever written there: the script refuses.

`figures/` holds the RQ1-RQ4 charts and tables for the report and slides. `python tools/make_figures.py` regenerates all of it from the CSVs above in one command (deterministic: unchanged CSVs give identical files). What is not yet measured is listed in `figures/README.md`; commit the figures together with the results they were drawn from.
