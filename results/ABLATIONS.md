# A1-A4 ablation results

## Status

**Not run.** Ablation configurations and queue scripts are implemented, but no renderer-backed dataset v1 or NVIDIA GPU allocation is available on this host. Missing rows must not be interpreted as evidence.

| Ablation | Variants | Config status | Result status |
| --- | --- | --- | --- |
| A1 inputs | colour only / +normal / +normal+depth | implemented | not run |
| A2 albedo demodulation | on / off | implemented | not run |
| A3 gradient loss | on / off | implemented | not run |
| A4 base width | 16 / 32 / 48 | implemented | not run |

## Execution plan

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
