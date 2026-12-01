# Dataset v1: plan, budget and run book (#22)

Dataset v1 is the training set for the full denoiser (PDD §6.4): six designed
scenes, 512x512, 8 noisy 1-spp renders per frame sharing one AOV set, and a
2048-spp reference per frame.

| Config | Frames | Train | Val | Test | Disk |
| --- | --- | --- | --- | --- | --- |
| `configs/datasets/v1_lean.json` | 600 | cornell, mirror_glass, studio, mesh_cluster: 120 each | checker: 60 | gallery, held_out: 30 each | 10.7 GB |
| `configs/datasets/v1_target.json` | 1,500 | 300 each | 100 | 100 each | 26.7 GB |

## Status

The tooling is ready and rehearsed at the real settings. The render itself
waits for:

- ~~**#9** scene loader~~ and ~~**#18** scene library~~: `scenes/` now holds the seven scenes
  the configs reference, with orbit cameras ([`scenes/README.md`](../scenes/README.md),
  previews in [`docs/scenes/`](scenes/previews.md)). Each was run through `lumen_dataset`
  once at 64x64 on the CPU back end to confirm it produces a complete frame; the rehearsal
  costs below were measured with the built-in stand-ins and the real scenes have not yet been
  timed on the GPU.
- **#23** the overnight job queue (the shard commands below are plain command
  lines, so any queue format can wrap them).
- **#21** Gate G1 go decision.

## Measured cost (rehearsal on the dev laptop)

`configs/datasets/v1_rehearsal.json` renders 16 frames at the v1 settings with
built-in stand-ins (RTX 4060 Laptop GPU, CUDA 13.5):

| Stand-in | For | GPU s / frame | Rays / path | Mrays/s |
| --- | --- | --- | --- | --- |
| S1 Cornell box | cornell, studio | 2.04 | 4.42 | 1,165 |
| S2 mirror + glass | mirror_glass, checker | 0.35 | 2.93 | 4,513 |
| S3, 100k random triangles | mesh_cluster | 37.05 | 3.36 | 49 |
| S4 unseen layout | gallery, held_out | 1.74 | 4.03 | 1,249 |

Every frame is 17.9 MB (the PDD estimate is 17.8 MB). The rehearsal took
2.8 minutes wall clock for 16 frames; `--report` and `--checksums` ran clean
(210 files hashed).

Two corrections to the PDD §7.2 planning assumptions:

1. **Paths are shorter than assumed.** The PDD assumes 8 rays per path; the
   measured mean is 2.9-4.4 (Russian roulette and escaping rays end most paths
   early). The `--dry-run` budget keeps the conservative 8.
2. **Throughput is bimodal.** Analytic scenes trace 1.2-4.5 Grays/s, far above
   the PDD's 50-300 Mrays/s range; the random-triangle stand-in traces
   49 Mrays/s, at the bottom of it. The triangle-heavy scene dominates the
   budget. The GPU performance pass (#27) targets exactly this case, and a
   coherent mesh (as `mesh_cluster` will be) builds a much tighter BVH than a
   random soup.

### Projected GPU time

Using the stand-in that matches each scene (S1 for studio as well):

| | cornell | mirror_glass | studio | mesh_cluster | checker | gallery + held_out | **Total** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lean, dev laptop | 0.07 h | 0.01 h | 0.07 h | 1.24 h | 0.01 h | 0.03 h | **~1.4 GPU-h** |
| Target, dev laptop | 0.17 h | 0.03 h | 0.17 h | 3.09 h | 0.01 h | 0.10 h | **~3.6 GPU-h** |

Both are far inside the PDD budget (lean 2.4-14.3 GPU-h, target 6.0-35.8 GPU-h
for data generation, before the 2x rerun headroom), and the 4070 Ti SUPER has
2.75x the CUDA cores of the dev laptop GPU. **No §7.6 levers are needed**:
keep 2048-spp references, 512x512 frames and the full frame counts. Record this
in `DECISIONS.md` (#5) together with the target-machine E3 number at Gate G1.

## Run book

```
# 0. Budget with the measured target-machine throughput (from E3 / the rehearsal)
python tools/make_dataset.py --config configs/datasets/v1_lean.json --dry-run --mrays <measured>

# 1. Rehearse on the target machine (16 frames, ~3 minutes)
python tools/make_dataset.py --config configs/datasets/v1_rehearsal.json --out data/v1_rehearsal

# 2. Queue the real render as N overnight jobs (one command per job)
python tools/make_dataset.py --config configs/datasets/v1_lean.json --out data/v1_lean --emit-jobs 4

# 3. Progress and GPU-hours at any time (reads frame.json files; safe while jobs run)
python tools/make_dataset.py --config configs/datasets/v1_lean.json --out data/v1_lean --report

# 4. When report shows 600/600: spot-check reproducibility, validate, hash
python tools/make_dataset.py --config configs/datasets/v1_lean.json --out data/v1_lean --verify 5
<data-contract validator from #6> data/v1_lean
python tools/make_dataset.py --config configs/datasets/v1_lean.json --out data/v1_lean --checksums

# 5. Commit data/v1_lean/{manifest.json, report.json, SHA256SUMS} under datasets/v1_lean/
#    and log the GPU-hours from report.json in DECISIONS.md.
```

Interrupted jobs resume automatically (frames with a `frame.json` are
skipped). If a job dies mid-frame, that frame is re-rendered from scratch on
the next run.
