"""Full-frame denoising with albedo demodulation, padding, fp16, and synchronized timing."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .exr import read_exr, write_exr
from .model import UNetDenoiser
from .train import git_commit, select_device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def load_model(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[UNetDenoiser, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    input_channels = (
        3
        + (3 if config.get("use_normal", True) else 0)
        + (1 if config.get("use_depth", True) else 0)
    )
    model = UNetDenoiser(
        input_channels=input_channels,
        output_channels=3,
        base_width=int(config.get("base_width", 32)),
        depth=int(config.get("depth", 4)),
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, config


def _pad_to_stride(x: torch.Tensor, stride: int) -> tuple[torch.Tensor, tuple[int, int]]:
    height, width = x.shape[-2:]
    pad_h = (stride - height % stride) % stride
    pad_w = (stride - width % stride) % stride
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, (height, width)


def _prepare_tensors(
    frame_dir: Path,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, int]]:
    def load(name: str) -> torch.Tensor:
        arr = read_exr(frame_dir / name).astype(np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    noisy = load(f"beauty_s{seed}.exr")
    albedo = load("albedo.exr")
    normal = load("normal.exr")
    depth = load("depth.exr")
    return noisy, albedo, normal, depth, tuple(noisy.shape[-2:])


def _run_denoise(
    model: UNetDenoiser,
    noisy: torch.Tensor,
    albedo: torch.Tensor,
    normal: torch.Tensor,
    depth: torch.Tensor,
    config: dict[str, Any],
) -> torch.Tensor:
    clamp_value = float(config.get("firefly_clamp", 10.0))
    noisy = torch.clamp(noisy, max=clamp_value)
    if config.get("demodulate", True):
        colour = noisy / (albedo + 1e-3)
    else:
        colour = noisy
    parts = [colour]
    if config.get("use_normal", True):
        parts.append(normal)
    if config.get("use_depth", True):
        parts.append(depth)
    inputs = torch.cat(parts, dim=1)
    padded, (height, width) = _pad_to_stride(inputs, model.stride)
    prediction = model(padded)[:, :, :height, :width]
    if config.get("demodulate", True):
        prediction = prediction * albedo
    return torch.clamp_min(prediction, 0.0)


def denoise_frame(
    checkpoint: str | Path,
    frame_dir: str | Path,
    output_dir: str | Path,
    seed: int = 0,
    device_name: str = "auto",
    warmup: int = 3,
    repeats: int = 20,
) -> dict[str, Any]:
    """Denoise one frame and write ``denoised_s<seed>.exr`` plus ``timing.json``."""

    device = select_device(device_name)
    model, config = load_model(checkpoint, device)
    use_fp16 = device.type == "cuda"
    if use_fp16:
        model.half()
    frame_dir = Path(frame_dir)
    noisy, albedo, normal, depth, original_shape = _prepare_tensors(frame_dir, seed, device)
    if use_fp16:
        noisy = noisy.half()
        albedo = albedo.half()
        normal = normal.half()
        depth = depth.half()

    times: list[float] = []
    output: torch.Tensor | None = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad():
        for _ in range(warmup):
            _run_denoise(model, noisy, albedo, normal, depth, config)
        synchronize(device)
        for _ in range(repeats):
            started = time.perf_counter()
            output = _run_denoise(model, noisy, albedo, normal, depth, config)
            synchronize(device)
            times.append((time.perf_counter() - started) * 1000.0)
    assert output is not None

    image = output[0].float().cpu().permute(1, 2, 0).numpy().astype(np.float16)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"denoised_s{seed}.exr"
    write_exr(output_path, image)
    peak_vram = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    )
    result = {
        "frame_dir": str(frame_dir),
        "output": str(output_path),
        "seed": seed,
        "shape": list(original_shape),
        "device": device.type,
        "precision": "fp16" if use_fp16 else "fp32",
        "warmup": warmup,
        "repeats": repeats,
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "peak_vram_gb": peak_vram,
        "target_ms": 20.0,
        "target_vram_gb": 2.0,
        "meets_runtime_target": statistics.median(times) < 20.0,
        "meets_vram_target": peak_vram < 2.0 if device.type == "cuda" else None,
        "commit_hash": git_commit(),
    }
    (output_dir / "timing.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def infer_split(
    checkpoint: str | Path,
    dataset_root: str | Path,
    split: str,
    output_root: str | Path,
    seed: int = 0,
    device_name: str = "auto",
    warmup: int = 3,
    repeats: int = 20,
) -> list[dict[str, Any]]:
    dataset_root = Path(dataset_root)
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    results = []
    for scene in manifest["scenes"].get(split, []):
        for frame in manifest["frames"][scene]:
            results.append(
                denoise_frame(
                    checkpoint,
                    dataset_root / scene / frame,
                    Path(output_root) / scene / frame,
                    seed=seed,
                    device_name=device_name,
                    warmup=warmup,
                    repeats=repeats,
                )
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("input", type=Path, help="frame directory or dataset root with --split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", help="dataset split to denoise; input is then the dataset root")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        if args.split:
            results = infer_split(
                args.checkpoint,
                args.input,
                args.split,
                args.output,
                seed=args.seed,
                device_name=args.device,
                warmup=args.warmup,
                repeats=args.repeats,
            )
        else:
            results = [
                denoise_frame(
                    args.checkpoint,
                    args.input,
                    args.output,
                    seed=args.seed,
                    device_name=args.device,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
            ]
    except Exception as exc:
        print(f"inference failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"frames": len(results), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
