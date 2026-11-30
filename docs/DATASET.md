# Dataset generation

`tools/make_dataset.py` turns a dataset config into rendered frames plus a
`manifest.json`, by calling `build/apps/lumen_dataset` once per chunk of 10
frames. The file layout and conventions follow the data contract (#6, PDD §5.3).

```
python tools/make_dataset.py --config configs/datasets/poc_toy.json --dry-run --mrays 300
python tools/make_dataset.py --config configs/datasets/poc_toy.json --out data/poc_toy
python tools/make_dataset.py --config configs/datasets/poc_toy.json --out data/poc_toy --verify 3
```

## What one frame contains

```
<out>/<scene>/<frame:04d>/
  albedo.exr normal.exr depth.exr   one anti-aliased AOV pass (aov_spp samples, default 16)
  beauty_s0.exr ... beauty_s7.exr   8 independent noisy renders (noisy_spp each, default 1)
  ref.exr                           reference, ref_spp samples (default 2048), same estimator (FR-7)
  frame.json                        camera, seeds, timings; written last
```

The 8 noisy renders share one set of AOVs (PDD §6.4). The camera follows the
scene's orbit path (`OrbitSpec`: target, radius, height, start angle, sweep);
frame `f` of `N` sits at `start + f / N * sweep` (or `f / (N - 1)` for a
partial sweep, so both ends are included).

## Reproducibility

Every random stream is a pure function of the frame:

```
seed = base_seed + 1024 * frame + stream     (noisy render k: stream k, AOV: 1022, reference: 1023)
```

Given the manifest (which embeds the config, renderer settings and commit), the
same back end on the same GPU regenerates every EXR byte for byte;
`--verify N` re-renders N random frames into a temporary directory and compares
them. The CPU and GPU back ends agree to within the E2 tolerance but not
bit for bit (FMA contraction and device math).

## Resuming and splitting work

- A frame counts as done once `frame.json` exists; the driver skips done
  frames by default (`--no-skip` re-renders), so an interrupted run resumes.
- `--shard i/n` renders every n-th chunk starting at chunk i. Queue `n`
  overnight jobs (`--shard 0/n` ... `--shard n-1/n`, PDD §7.5); each one writes
  the manifest when it finishes, and the last one leaves a complete manifest.

## Budget

`--dry-run` prints rays per frame, disk size and GPU time at the given
throughputs (PDD §7.3 formula, assuming 8 rays per path). Pass the measured
E3 number with `--mrays` once it exists.

## Manifest

`manifest.json` is a superset of the PDD §5.3 example: `schema_version`,
`resolution`, `noisy_spp`, `ref_spp`, `seeds` and `scenes` (scene names per
split) as in the PDD, plus `splits` (exact frame ranges per split, used by the
PoC toy set where splits cut through scenes), `frames`, `aov_spp`,
`seed_rule`, `renderer`, `conventions`, the full `config`, `commit`, `dirty`,
`environment` and `created`.

## Configs

| Config | Purpose |
| --- | --- |
| `configs/datasets/poc_toy.json` | PoC E5/E6: S1 + S2 x 60 frames, S4 x 15, 256x256; train frames 0-44, held-out views 45-59, unseen S4 |
| `configs/datasets/v1_lean.json`, `v1_target.json` | Dataset v1 (see [DATASET_V1.md](DATASET_V1.md)); needs the scene loader (#9) and scenes (#18) |
| `configs/datasets/v1_rehearsal.json` | v1 settings with built-in stand-in scenes, to measure cost and rehearse the run |

Other driver modes: `--emit-jobs N` prints N shard commands for the job queue,
`--report` summarizes completion, GPU-hours and disk use (also `report.json`),
`--checksums` writes `SHA256SUMS`.

## Measured: PoC toy dataset (dev laptop)

`make_dataset.py --config configs/datasets/poc_toy.json --out data/poc_toy` on
the RTX 4060 Laptop GPU (commit of the #15 branch): 135 frames in 59 s wall
clock, 0.012 GPU-hours of kernel time, 588 MB on disk. `--verify 4` reported
all regenerated frames identical. The data lives in `data/` (git-ignored); hand
it to the loader and validator work (#7, #16) by copying the folder or
regenerating it from the manifest.

![noisy, reference, albedo, normal, depth for S1, S2, S4](images/poc_toy_frames.png)
