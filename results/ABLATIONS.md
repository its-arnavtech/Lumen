# A1-A4 ablation results

## Status

**Run.** Results, discussion and the reproducing command: [`results/ablations/README.md`](ablations/README.md). Every variant is trained with two seeds and scored on the validation and test splits by `tools/run_ablations.py`. An earlier run without gradient clipping, superseded, is kept in [`results/ablations/no_grad_clip/`](ablations/no_grad_clip/README.md).

| Ablation | Variants | Result status |
| --- | --- | --- |
| A1 inputs | colour only / +normal / +normal+depth | run |
| A2 albedo demodulation | on / off | run |
| A3 gradient loss | on / off | run |
| A4 base width | 16 / 32 / 48 | run |

## Execution plan (job-queue alternative)

```bash
# Generate one queue job per variant.
lumen-ablations --write-queue

# Run overnight through the strict sequential queue.
python tools/run_jobs.py --repo-root . --watch --poll-seconds 60

# Collate outputs after the queue finishes.
lumen-ablations --collect outputs/ablations --csv results/ablations.csv --report results/ABLATIONS.md
```

## Discussion framework

A1 answers whether geometry AOVs improve validation quality beyond colour alone. A2 tests decision D6, albedo demodulation. A3 tests whether gradient loss improves structure without over-smoothing. A4 measures whether extra width justifies training/inference cost. If compute is tight, PDD section 7.6 says to cut A4 first and A3 second, preserving input and demodulation evidence because those decisions affect the final model interface.
