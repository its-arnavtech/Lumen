# Training pipeline

## One command per stage

```bash
# 1. Validate renderer output.
lumen-validate-dataset data/dataset_v1

# 2. Convert EXR to per-split memmaps.
lumen-convert-dataset data/dataset_v1 data/memmaps/dataset_v1 --force

# 3. Train on the target GPU. Long runs must go through jobs/pending.
lumen-train configs/train/full.yaml

# 4. Resume after interruption.
lumen-train configs/train/full.yaml --resume outputs/full_v1/checkpoints/last.pt
```

`configs/train/full_second_seed.yaml` is the optional second full run if dataset target size is reached.

## Checkpoint contract

Every epoch writes:

- `checkpoints/epoch_XXXX.pt`
- `checkpoints/last.pt`
- `checkpoints/best.pt` when validation PSNR improves

Each checkpoint stores model, optimizer, scheduler, AMP scaler, epoch, best validation PSNR, resolved config, seed, parameter count, and git commit. `--resume` restores all training state and continues at the next epoch.

## Logging

`validation_log.csv` gets one row per epoch: train loss, validation PSNR/SSIM, learning rate, epoch seconds, peak CUDA memory, the number of steps AMP skipped for non-finite gradients, and the median and maximum gradient norm with the fraction of steps that were clipped. A fresh run replaces the log; `--resume` appends to it. `training_summary.json` records device, AMP state, channels-last state, parameter count, wall time, GPU-hour estimate, GPU utilization samples when `nvidia-smi` is available, peak VRAM, seed, and commit.

## Resource controls

- AdamW, initial learning rate 1e-3, cosine decay.
- Global gradient-norm clipping at 1.0 (`grad_clip_norm`, 0 disables it), applied after AMP unscaling. The typical norm is 0.2-0.3, so the clip only catches spikes; without it some seeds diverge (DECISIONS.md D13). It does not prevent fp16 activation overflow: if a log shows every step of an epoch skipped, the run has stalled and needs bf16 autocast or a restart from an earlier checkpoint.
- Random 128x128 crops, batch 16 in the full config.
- `loader: cpu` (default) builds training batches in DataLoader workers with `MemmapCropDataset`. `loader: gpu` (`lumen.gpu_crops`) keeps albedo, normal, depth and reference in VRAM as fp16 (2.4 GB for dataset v1 lean) and cuts, demodulates, encodes, rotates and flips the crops there; the noisy frames go to VRAM only when they fit, otherwise workers copy just the raw noisy crops. Validation always uses the CPU loader. On the development laptop (RTX 4060 Laptop, 8 GB) one baseline run takes 7.6 s per epoch with either loader once the page cache is warm; the GPU loader starts faster (first epoch 32 s instead of 49 s). It should matter more when the training split does not fit in the page cache, which this benchmark did not measure.
- fp16 AMP is enabled only on CUDA; CPU/MPS automatically use fp32.
- Channels-last is enabled in full configs.
- Firefly clamp, colour scaling, flips, rotations, albedo demodulation, normal input, and depth input are explicit config keys.
- Checkpoint selection uses validation-scene PSNR only.

## Smoke test

```bash
lumen-make-toy-data build/synthetic_smoke --force
lumen-convert-dataset build/synthetic_smoke build/memmaps/synthetic_smoke --force
lumen-train configs/train/toy.yaml \
  --set data_root=build/memmaps/synthetic_smoke \
  --set output_dir=outputs/smoke \
  --set crop_size=32 --set device=cpu --set amp=false
```

Synthetic smoke data is procedural and not renderer evidence.
