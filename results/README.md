# results/

One folder per experiment (`e1/` ... `e7/`, `bench/`), one CSV per run.
Every CSV row carries the commit hash and the environment block from
`tools/capture_env.py` (PDD NFR-6). Only measured values go here, never
estimates (PoC §10).

`e1/summary.md` is the H1 entry (furnace mean and RMSE-vs-spp slope); `python tools/run_e1.py` regenerates it.
