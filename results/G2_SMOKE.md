# Gate G2 smoke result

**G2 is not passed.** The software chain executed end-to-end on procedural synthetic smoke data, but that data is not renderer output. The decision log entry in `DECISIONS.md` is deliberately marked `not_passed`.

Completed chain:

1. validate dataset,
2. denoise every test frame,
3. evaluate noisy and U-Net outputs,
4. write per-frame and summary CSVs,
5. append a dated decision entry.

Raw outputs are under `results/g2_smoke/`. A real G2 pass requires renderer-backed held-out frames and the command chain in `docs/G2_PIPELINE.md`.
