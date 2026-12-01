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
from .features import decode_colour, depth_normalize, encode_colour, input_transform
from .manifest import load_manifest, split_frames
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
    """Loads a training checkpoint (.pt) or an exported weight file (.lwt)."""
    if Path(checkpoint_path).suffix.lower() == ".lwt":
        from .export import load_lwt_model

        model, config = load_lwt_model(checkpoint_path)
        return model.to(device).eval(), config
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
    transform = input_transform(config)
    if config.get("demodulate", True):
        colour = noisy / (albedo + 1e-3)
    else:
        colour = noisy
    parts = [encode_colour(colour, transform)]
    if config.get("use_normal", True):
        parts.append(normal)
    if config.get("use_depth", True):
        if depth_normalize(config):
            depth = depth / torch.clamp_min(depth.amax(dim=(1, 2, 3), keepdim=True), 1e-6)
        parts.append(depth)
    inputs = torch.cat(parts, dim=1)
    padded, (height, width) = _pad_to_stride(inputs, model.stride)
    if padded.is_cuda:
        padded = padded.contiguous(memory_format=torch.channels_last)
    prediction = decode_colour(model(padded)[:, :, :height, :width].float(), transform).to(noisy.dtype)
    if config.get("demodulate", True):
        prediction = prediction * albedo
    return torch.clamp_min(prediction, 0.0)


class Denoiser:
    """A loaded checkpoint ready to denoise frames: one model load for any number of frames.

    On CUDA the weights run in fp16 with channels-last memory and cuDNN autotuning; elsewhere fp32.
    """

    def __init__(self, checkpoint: str | Path, device_name: str = "auto", fp16: bool | None = None):
        self.device = select_device(device_name)
        self.model, self.config = load_model(checkpoint, self.device)
        self.fp16 = (self.device.type == "cuda") if fp16 is None else bool(fp16)
        self.checkpoint = str(checkpoint)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            self.model = self.model.to(memory_format=torch.channels_last)
        if self.fp16:
            self.model.half()

    @property
    def dtype(self) -> torch.dtype:
        return torch.float16 if self.fp16 else torch.float32

    def to_tensor(self, image: np.ndarray) -> torch.Tensor:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype)

    def load_frame(self, frame_dir: str | Path, seed: int = 0) -> tuple[torch.Tensor, ...]:
        frame_dir = Path(frame_dir)
        return tuple(
            self.to_tensor(read_exr(frame_dir / name))
            for name in (f"beauty_s{seed}.exr", "albedo.exr", "normal.exr", "depth.exr")
        )

    @torch.no_grad()
    def __call__(self, noisy, albedo, normal, depth) -> torch.Tensor:  # noqa: ANN001
        return _run_denoise(self.model, noisy, albedo, normal, depth, self.config)

    def denoise_arrays(
        self, noisy: np.ndarray, albedo: np.ndarray, normal: np.ndarray, depth: np.ndarray
    ) -> np.ndarray:
        """HxWx3 / HxWx1 float arrays in, HxWx3 float32 denoised radiance out."""
        out = self(*(self.to_tensor(a) for a in (noisy, albedo, normal, depth)))
        return out[0].float().permute(1, 2, 0).cpu().numpy()

    def time(self, inputs: tuple[torch.Tensor, ...], warmup: int, repeats: int) -> tuple[torch.Tensor, list[float]]:
        output = None
        with torch.no_grad():
            for _ in range(warmup):
                self(*inputs)
            synchronize(self.device)
            times: list[float] = []
            for _ in range(max(1, repeats)):
                started = time.perf_counter()
                output = self(*inputs)
                synchronize(self.device)
                times.append((time.perf_counter() - started) * 1000.0)
        assert output is not None
        return output, times

    def denoise_frame(
        self,
        frame_dir: str | Path,
        output_dir: str | Path,
        seed: int = 0,
        warmup: int = 3,
        repeats: int = 20,
    ) -> dict[str, Any]:
        """Denoise one frame directory; write ``denoised_s<seed>.exr`` and ``timing.json``."""
        frame_dir = Path(frame_dir)
        inputs = self.load_frame(frame_dir, seed)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        output, times = self.time(inputs, warmup, repeats)
        image = output[0].float().cpu().permute(1, 2, 0).numpy().astype(np.float16)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"denoised_s{seed}.exr"
        write_exr(output_path, image)
        on_gpu = self.device.type == "cuda"
        peak_vram = float(torch.cuda.max_memory_allocated(self.device) / (1024**3)) if on_gpu else 0.0
        median = statistics.median(times)
        result = {
            "frame_dir": str(frame_dir),
            "output": str(output_path),
            "checkpoint": self.checkpoint,
            "seed": seed,
            "shape": list(inputs[0].shape[-2:]),
            "device": torch.cuda.get_device_name(self.device) if on_gpu else self.device.type,
            "device_type": self.device.type,
            "precision": "fp16" if self.fp16 else "fp32",
            "synchronized": self.device.type in ("cuda", "mps"),
            "timed": "network + demodulation + padding on device tensors; excludes EXR I/O and host copies",
            "warmup": warmup,
            "repeats": len(times),
            "median_ms": median,
            "min_ms": min(times),
            "max_ms": max(times),
            "peak_vram_gb": peak_vram,
            "target_ms": 20.0,
            "target_vram_gb": 2.0,
            "meets_runtime_target": median < 20.0,
            "meets_vram_target": peak_vram < 2.0 if on_gpu else None,
            "commit_hash": git_commit(),
        }
        (output_dir / "timing.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result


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
    return Denoiser(checkpoint, device_name).denoise_frame(frame_dir, output_dir, seed, warmup, repeats)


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
    denoiser = Denoiser(checkpoint, device_name)
    return [
        denoiser.denoise_frame(
            dataset_root / scene / frame,
            Path(output_root) / scene / frame,
            seed=seed,
            warmup=warmup,
            repeats=repeats,
        )
        for scene, frame in split_frames(load_manifest(dataset_root), split)
    ]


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
