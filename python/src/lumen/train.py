"""Reproducible U-Net training pipeline with checkpoint resume and validation logging."""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .dataset import MemmapCropDataset
from .features import decode_colour
from .features import input_transform as config_transform
from .gpu_crops import GpuCropLoader
from .losses import CompressedGradientLoss, power_compress
from .metrics import psnr, ssim
from .model import UNetDenoiser, parameter_count


@dataclass
class TrainConfig:
    data_root: str = "build/memmaps/tiny"
    output_dir: str = "outputs/toy"
    train_split: str = "train"
    val_split: str = "val"
    crop_size: int = 128
    batch_size: int = 16
    epochs: int = 50
    num_workers: int = 0
    # Training-batch builder: "cpu" (MemmapCropDataset in DataLoader workers) or "gpu" (lumen.gpu_crops:
    # crops cut and transformed on the GPU; only the noisy crops go through workers when the noisy
    # frames do not fit in VRAM). Validation always uses the CPU loader.
    loader: str = "cpu"
    base_width: int = 32
    depth: int = 3
    use_normal: bool = True
    use_depth: bool = True
    demodulate: bool = True
    firefly_clamp: float = 10.0
    colour_scaling: bool = True
    # Network encodings (lumen.features): "none" or "log1p" colour, depth / frame max.
    input_transform: str = "none"
    depth_normalize: bool = False
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    # Clip the global gradient norm to this value before each optimizer step; 0 disables clipping.
    # Without it one outsized step can push the weights to where fp16 activations overflow and
    # training never recovers (results/ablations, DECISIONS.md D13).
    grad_clip_norm: float = 0.0
    colour_weight: float = 0.9
    gradient_weight: float = 0.1
    seed: int = 0
    amp: bool = True
    channels_last: bool = True
    device: str = "auto"
    max_train_batches: int | None = None
    validation_batches: int = 8
    overfit_iterations: int = 100
    # Keep epoch_<n>.pt every N epochs (best.pt and last.pt are always written). 0 keeps none.
    checkpoint_every: int = 10


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> TrainConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream) or {}
    if overrides:
        raw.update(overrides)
    valid = set(TrainConfig.__dataclass_fields__)
    unknown = sorted(set(raw) - valid)
    if unknown:
        raise ValueError(f"unknown training config keys: {unknown}")
    return TrainConfig(**raw)


def parse_overrides(values: list[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"override must be key=value, got {value!r}")
        key, raw = value.split("=", 1)
        overrides[key] = yaml.safe_load(raw)
    return overrides


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_gpu_loader(config: TrainConfig, device: torch.device) -> GpuCropLoader:
    return GpuCropLoader(
        config.data_root,
        config.train_split,
        device,
        crop_size=config.crop_size,
        batch_size=config.batch_size,
        seed=config.seed,
        use_normal=config.use_normal,
        use_depth=config.use_depth,
        demodulate=config.demodulate,
        firefly_clamp=config.firefly_clamp,
        colour_scaling=config.colour_scaling,
        input_transform=config.input_transform,
        depth_normalize=config.depth_normalize,
        num_workers=config.num_workers,
    )


def make_loader(config: TrainConfig, split: str, training: bool) -> DataLoader:
    dataset = MemmapCropDataset(
        config.data_root,
        split=split,
        crop_size=config.crop_size,
        training=training,
        seed=config.seed,
        use_normal=config.use_normal,
        use_depth=config.use_depth,
        demodulate=config.demodulate,
        firefly_clamp=config.firefly_clamp,
        colour_scaling=config.colour_scaling,
        input_transform=config.input_transform,
        depth_normalize=config.depth_normalize,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=training,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers > 0,
    )


def build_model(config: TrainConfig) -> UNetDenoiser:
    input_channels = 3 + (3 if config.use_normal else 0) + (1 if config.use_depth else 0)
    return UNetDenoiser(
        input_channels=input_channels,
        output_channels=3,
        base_width=config.base_width,
        depth=config.depth,
    )


class GpuUtilizationMonitor:
    """Best-effort nvidia-smi utilization sampler used only for experiment logs."""

    def __init__(self, device: torch.device, interval: float = 1.0) -> None:
        self.enabled = device.type == "cuda"
        self.interval = interval
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            self.samples.append(float(out.strip().splitlines()[0]))
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, float | None]:
        if not self.samples:
            return {"gpu_utilization_mean_percent": None, "gpu_utilization_max_percent": None}
        return {
            "gpu_utilization_mean_percent": float(np.mean(self.samples)),
            "gpu_utilization_max_percent": float(np.max(self.samples)),
        }


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
    return nullcontext()


def gradient_norm_stats(norms: list[torch.Tensor], clip: float) -> dict[str, float]:
    """Median and max of one epoch's finite per-step gradient norms, and the fraction of steps whose
    norm exceeded the clip threshold (steps AMP skipped have a non-finite norm and are left out)."""
    if not norms:
        return {"grad_norm_median": float("nan"), "grad_norm_max": float("nan"), "clipped_fraction": 0.0}
    values = torch.stack(norms).float().cpu()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        return {"grad_norm_median": float("nan"), "grad_norm_max": float("nan"), "clipped_fraction": 0.0}
    clipped = float((values > clip).float().mean()) if clip > 0 else 0.0
    return {
        "grad_norm_median": float(values.median()),
        "grad_norm_max": float(values.max()),
        "clipped_fraction": clipped,
    }


def peak_vram_gb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024**3))


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_val_psnr: float,
    config: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val_psnr": best_val_psnr,
            "config": asdict(config),
            "commit_hash": git_commit(),
            "parameter_count": parameter_count(model),
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    return torch.load(path, map_location=device, weights_only=False)


def validate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    max_batches: int,
    transform: str = "none",
) -> dict[str, float]:
    model.eval()
    psnrs: list[float] = []
    ssims: list[float] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            if batch_index >= max_batches:
                break
            inputs = batch["input"].to(device)
            targets = batch["target"].to(device)
            if inputs.shape[-2:] != targets.shape[-2:]:
                raise ValueError("input/target spatial shape mismatch")
            with autocast_context(device, amp_enabled):
                prediction = model(inputs)
            prediction = decode_colour(prediction.float(), transform)
            pred_c = power_compress(prediction)
            target_c = power_compress(targets.float())
            psnrs.append(float(psnr(pred_c, target_c, data_range=1.0).cpu()))
            ssims.append(float(ssim(pred_c, target_c, data_range=1.0).cpu()))
    model.train()
    return {
        "psnr": float(np.mean(psnrs)) if psnrs else float("nan"),
        "ssim": float(np.mean(ssims)) if ssims else float("nan"),
    }


def overfit_one_batch(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    config: TrainConfig,
    device: torch.device,
) -> dict[str, float]:
    criterion = CompressedGradientLoss(config.colour_weight, config.gradient_weight)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    inputs = batch["input"].to(device)
    targets = batch["target"].to(device)
    amp_enabled = bool(config.amp and device.type == "cuda")
    model.train()
    transform = config_transform(config)
    initial = float(criterion(decode_colour(model(inputs), transform), targets).detach().cpu())
    loss_value = initial
    for _ in range(config.overfit_iterations):
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_enabled):
            prediction = decode_colour(model(inputs).float(), transform)
            loss = criterion(prediction, targets)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().cpu())
    return {"initial_loss": initial, "final_loss": loss_value}


def train(
    config: TrainConfig, resume: str | Path | None = None, overfit: bool = False
) -> dict[str, Any]:
    set_seed(config.seed)
    device = select_device(config.device)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.resolved.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=True), encoding="utf-8"
    )

    if config.loader not in ("cpu", "gpu"):
        raise ValueError(f"loader must be 'cpu' or 'gpu', not {config.loader!r}")
    train_loader = (
        make_gpu_loader(config, device)
        if config.loader == "gpu"
        else make_loader(config, config.train_split, training=True)
    )
    try:
        val_loader = make_loader(config, config.val_split, training=False)
    except (KeyError, ValueError):
        val_loader = make_loader(config, config.train_split, training=False)

    model = build_model(config).to(device)
    if config.channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    amp_enabled = bool(config.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    criterion = CompressedGradientLoss(config.colour_weight, config.gradient_weight)
    transform = config_transform(config)

    start_epoch = 0
    best_val_psnr = float("-inf")
    if resume:
        checkpoint = load_checkpoint(resume, device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_psnr = float(checkpoint.get("best_val_psnr", best_val_psnr))

    if overfit:
        batch = next(iter(train_loader))
        result = overfit_one_batch(model, batch, config, device)
        result.update({"device": device.type, "parameters": parameter_count(model)})
        (output / "overfit_result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    log_path = output / "validation_log.csv"
    fieldnames = [
        "epoch",
        "train_loss",
        "val_psnr",
        "val_ssim",
        "learning_rate",
        "epoch_seconds",
        "peak_vram_gb",
        "skipped_steps",
        "grad_norm_median",
        "grad_norm_max",
        "clipped_fraction",
    ]
    write_header = not log_path.exists() or not resume
    if not write_header:
        # Resuming a log written before a column was added: keep its header so rows stay aligned.
        with log_path.open("r", newline="", encoding="utf-8") as existing:
            fieldnames = next(csv.reader(existing), None) or fieldnames
    training_started = time.perf_counter()
    with log_path.open("w" if write_header else "a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with GpuUtilizationMonitor(device) as gpu_monitor:
            for epoch in range(start_epoch, config.epochs):
                started = time.perf_counter()
                loss_sum = torch.zeros((), device=device)
                loss_count = 0
                skipped_steps = 0
                grad_norms: list[torch.Tensor] = []
                model.train()
                for batch_index, batch in enumerate(train_loader):
                    if (
                        config.max_train_batches is not None
                        and batch_index >= config.max_train_batches
                    ):
                        break
                    inputs = batch["input"].to(device)
                    targets = batch["target"].to(device)
                    if config.channels_last:
                        inputs = inputs.contiguous(memory_format=torch.channels_last)
                    optimizer.zero_grad(set_to_none=True)
                    with autocast_context(device, amp_enabled):
                        prediction = decode_colour(model(inputs).float(), transform)
                        loss = criterion(prediction, targets)
                    scaler.scale(loss).backward()
                    scale_before = scaler.get_scale() if amp_enabled else 1.0
                    # Unscale first so the norm (and the clip threshold) is in true gradient units.
                    scaler.unscale_(optimizer)
                    grad_norms.append(
                        clip_grad_norm_(
                            model.parameters(),
                            config.grad_clip_norm if config.grad_clip_norm > 0 else float("inf"),
                        ).detach()
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    if amp_enabled and scaler.get_scale() < scale_before:
                        skipped_steps += 1  # non-finite gradients: AMP skipped this step
                    loss_sum += loss.detach().float()  # no per-step host sync
                    loss_count += 1

                metrics = validate_model(
                    model,
                    val_loader,
                    device,
                    amp_enabled,
                    max_batches=config.validation_batches,
                    transform=transform,
                )
                scheduler.step()
                train_loss = float(loss_sum.cpu()) / loss_count if loss_count else float("nan")
                norm_stats = gradient_norm_stats(grad_norms, config.grad_clip_norm)
                elapsed = time.perf_counter() - started
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_psnr": metrics["psnr"],
                    "val_ssim": metrics["ssim"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch_seconds": elapsed,
                    "peak_vram_gb": peak_vram_gb(device),
                    "skipped_steps": skipped_steps,
                    **norm_stats,
                }
                writer.writerow(row)
                stream.flush()

                if metrics["psnr"] > best_val_psnr:
                    best_val_psnr = metrics["psnr"]
                    save_checkpoint(
                        output / "checkpoints" / "best.pt",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        epoch,
                        best_val_psnr,
                        config,
                    )
                every = int(config.checkpoint_every or 0)
                if every > 0 and ((epoch + 1) % every == 0 or epoch + 1 == config.epochs):
                    save_checkpoint(
                        output / "checkpoints" / f"epoch_{epoch:04d}.pt",
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        epoch,
                        best_val_psnr,
                        config,
                    )
                save_checkpoint(
                    output / "checkpoints" / "last.pt",
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best_val_psnr,
                    config,
                )

    wall_time_seconds = time.perf_counter() - training_started
    summary = {
        "device": device.type,
        "amp": amp_enabled,
        "channels_last": config.channels_last,
        "parameters": parameter_count(model),
        "epochs_completed": config.epochs - start_epoch,
        "best_val_psnr": best_val_psnr,
        "peak_vram_gb": peak_vram_gb(device),
        "seed": config.seed,
        "commit_hash": git_commit(),
        "wall_time_seconds": wall_time_seconds,
        "gpu_hours": wall_time_seconds / 3600.0 if device.type == "cuda" else 0.0,
        **gpu_monitor.summary(),
    }
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--resume", type=Path, help="checkpoint to resume")
    parser.add_argument("--overfit-one-batch", action="store_true")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="config override as key=value; may be repeated",
    )
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config, parse_overrides(args.overrides))
        summary = train(config, resume=args.resume, overfit=args.overfit_one_batch)
    except Exception as exc:
        print(f"training failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
