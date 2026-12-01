# Gate G2 command chain

Gate G2 is end-to-end denoising of a held-out scene: render, validate, denoise, evaluate, view/inspect. The orchestrator is intentionally file-based so each stage can also be rerun independently.

## Real renderer-backed run

```bash
# 1. Render held-out frames and write contract files plus manifest.
# Replace this command with the renderer invocation once Arnav's renderer lands.
export RENDER_CMD='renderer-cli --held-out --output {output}'

# 2. Run the whole chain. `{output}` in RENDER_CMD is replaced by the dataset path.
lumen-e2e-heldout data/heldout_g2 outputs/full_v1/checkpoints/best.pt \
  --output results/g2 \
  --renderer-command "$RENDER_CMD" \
  --record-decision

# 3. Inspect raw outputs.
cat results/g2/g2_result.json
cat results/g2/evaluation_summary.csv
```

The decision entry is appended to `DECISIONS.md` only when `--record-decision` is used. A pass requires renderer-backed data, successful validation, successful denoising of every test frame, and complete evaluation rows.

## Smoke test before renderer integration

```bash
lumen-make-toy-data build/synthetic_smoke --force
# train or obtain a checkpoint, then:
lumen-e2e-heldout build/synthetic_smoke outputs/toy/checkpoints/best.pt \
  --output results/g2_smoke \
  --allow-synthetic-smoke \
  --device cpu
```

Synthetic smoke data validates the software chain only. It is procedurally generated, is not Monte Carlo renderer output, and cannot pass G2.

## Failure handling

- Validation errors: inspect `results/g2/validation.json`; do not train or evaluate on invalid data.
- Missing denoised files: inspect per-frame `timing.json` and stderr from the calling job.
- Renderer failure: inspect `renderer_stdout.txt` and `renderer_stderr.txt`.
- If compute pressure threatens G2, drop Could items first (R7); do not shorten validation or hide failed rows.
