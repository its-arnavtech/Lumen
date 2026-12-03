"""Training batches cut and transformed on the GPU.

`MemmapCropDataset` does all the per-crop work in DataLoader workers: five memmap slices, an fp16 to
fp32 copy, demodulation, colour scaling, log encoding, rotations and flips in numpy. That becomes
the bottleneck when the 8 GB training split falls out of the page cache, for example when several
runs train at once and the workers wait on the disk.

`GpuCropLoader` draws the same random crops but keeps albedo, normal, depth and reference on the GPU
(fp16, 2.4 GB for dataset v1 lean) and does every transform there, one batch at a time. The noisy
frames (8 seeds per frame, 5.7 GB) go to the GPU too when they fit; otherwise DataLoader workers
only copy the raw fp16 noisy crop of each sample, which leaves the page cache just the noisy file to
hold. Sampling follows `MemmapCropDataset` in training mode: a uniform random frame, noisy seed and
crop per sample, a per-channel colour scale in [0.8, 1.2), a random multiple of 90 degrees of
rotation and random horizontal and vertical flips. The random streams differ, so runs are not
bit-identical to the CPU loader.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .features import encode_colour

ALBEDO_EPS = 1e-3  # as in MemmapCropDataset
CHUNK_FRAMES = 16  # frames per host-to-device copy while loading


def _to_device(array: np.ndarray, device: torch.device) -> torch.Tensor:
    """Copy a (possibly memory-mapped) fp16 array to the device in chunks, without a full host copy."""
    out = torch.empty(array.shape, dtype=torch.float16, device=device)
    for start in range(0, array.shape[0], CHUNK_FRAMES):
        chunk = np.array(array[start : start + CHUNK_FRAMES], dtype=np.float16, copy=True)  # writable
        out[start : start + chunk.shape[0]].copy_(torch.from_numpy(chunk))
    return out


class _CropDraws(Dataset):
    """One sample's random draws (frame, seed, crop origin, augmentation) and, when the noisy frames are
    not on the GPU, its raw fp16 noisy crop. Runs in DataLoader workers."""

    def __init__(self, root: Path, files: dict[str, str], frames: int, seeds: int, height: int, width: int,
                 crop: int, base_seed: int, samples: int, with_noisy: bool, colour_scaling: bool) -> None:
        self.root, self.files = root, files
        self.frames, self.seeds, self.height, self.width, self.crop = frames, seeds, height, width, crop
        self.base_seed, self.samples, self.with_noisy = base_seed, samples, with_noisy
        self.colour_scaling = colour_scaling
        self.noisy = None

    def __len__(self) -> int:
        return self.samples

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["noisy"] = None  # reopened in the worker; never pickle the memmap
        return state

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Same seeding and draw order as MemmapCropDataset.__getitem__ in training mode, so a sample
        # index (in the same process) names the same crop and augmentation on both paths.
        rng = np.random.default_rng([self.base_seed, index, torch.initial_seed() % (2**31)])
        frame = int(rng.integers(0, self.frames))
        seed = int(rng.integers(0, self.seeds))
        max_y, max_x = self.height - self.crop, self.width - self.crop
        y = int(rng.integers(0, max_y + 1)) if max_y else 0
        x = int(rng.integers(0, max_x + 1)) if max_x else 0
        scale = (rng.uniform(0.8, 1.2, size=3).astype(np.float32) if self.colour_scaling
                 else np.ones(3, np.float32))
        draw = {
            "frame": frame,
            "seed": seed,
            "y": y,
            "x": x,
            "scale": torch.from_numpy(scale),
            "rotation": int(rng.integers(0, 4)),
            "flip_w": bool(rng.integers(0, 2)),
            "flip_h": bool(rng.integers(0, 2)),
        }
        if self.with_noisy:
            if self.noisy is None:
                self.noisy = np.load(self.root / self.files["noisy"], mmap_mode="r")
            crop = self.noisy[frame, seed, y : y + self.crop, x : x + self.crop]
            draw["noisy"] = torch.from_numpy(np.ascontiguousarray(crop, dtype=np.float16))
        return draw


class GpuCropLoader:
    """Iterable of training batches ({"input", "target", "albedo"}, NCHW float32) built on `device`.

    One pass yields as many samples as `MemmapCropDataset` in training mode (frames x noisy seeds),
    in batches of `batch_size`.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        device: torch.device,
        crop_size: int = 128,
        batch_size: int = 16,
        seed: int = 0,
        use_normal: bool = True,
        use_depth: bool = True,
        demodulate: bool = True,
        firefly_clamp: float = 10.0,
        colour_scaling: bool = True,
        input_transform: str = "none",
        depth_normalize: bool = False,
        num_workers: int = 0,
        noisy_on_device: bool | None = None,
        vram_reserve_gb: float = 1.5,
    ) -> None:
        self.root = Path(root)
        self.device = torch.device(device)
        self.crop = int(crop_size)
        self.batch_size = int(batch_size)
        self.use_normal, self.use_depth, self.demodulate = use_normal, use_depth, demodulate
        self.firefly_clamp = float(firefly_clamp)
        self.colour_scaling = colour_scaling
        self.input_transform = (input_transform or "none").lower()

        with (self.root / "index.json").open("r", encoding="utf-8") as stream:
            index = json.load(stream)
        if split not in index["splits"]:
            raise KeyError(f"split {split!r} not present in {self.root / 'index.json'}")
        files = index["splits"][split]["files"]
        frames = len(index["splits"][split]["frames"])
        if frames == 0:
            raise ValueError(f"split {split!r} contains no frames")
        arrays = {name: np.load(self.root / files[name], mmap_mode="r") for name in ("noisy", "albedo", "normal", "depth", "ref")}
        _, seeds, height, width, _ = arrays["noisy"].shape
        if height < self.crop or width < self.crop:
            raise ValueError(f"crop_size {self.crop} exceeds frame shape {(height, width)}")

        self.albedo = _to_device(arrays["albedo"], self.device)
        self.ref = _to_device(arrays["ref"], self.device)
        self.normal = _to_device(arrays["normal"], self.device) if use_normal else None
        depth = _to_device(arrays["depth"], self.device) if (use_depth or depth_normalize) else None
        self.depth = depth if use_depth else None
        self.depth_scales = None
        if depth_normalize and depth is not None:
            peak = depth.float().amax(dim=(1, 2, 3))
            self.depth_scales = torch.where(peak > 0, peak, torch.ones_like(peak))  # as depth_scale_np

        noisy_bytes = arrays["noisy"].size * 2
        if noisy_on_device is None:
            noisy_on_device = self.device.type == "cuda" and _free_vram(self.device) - noisy_bytes > vram_reserve_gb * 2**30
        self.noisy = _to_device(arrays["noisy"], self.device) if noisy_on_device else None
        del arrays

        self.samples = frames * seeds  # MemmapCropDataset: frames x pairs_per_frame (= noisy seeds)
        self.draws = _CropDraws(self.root, files, frames, seeds, height, width, self.crop, seed, self.samples,
                                with_noisy=self.noisy is None, colour_scaling=colour_scaling)
        draws = self.draws
        workers = num_workers if self.noisy is None else 0  # nothing heavy left for workers to do
        self.loader = DataLoader(
            draws,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=workers > 0,
        )

    @property
    def noisy_on_device(self) -> bool:
        return self.noisy is not None

    def __len__(self) -> int:
        return math.ceil(self.samples / self.batch_size)

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        for draws in self.loader:
            yield self.assemble(draws)

    def assemble(self, draws: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Cut the crops one batch of draws names and apply the training transforms, on the device."""
        dev = self.device
        frame = draws["frame"].to(dev, non_blocking=True)
        y = draws["y"].to(dev, non_blocking=True)
        x = draws["x"].to(dev, non_blocking=True)
        offsets = torch.arange(self.crop, device=dev)
        rows = (y[:, None] + offsets)[:, :, None]  # (B, C, 1)
        cols = (x[:, None] + offsets)[:, None, :]  # (B, 1, C)
        f = frame[:, None, None]

        def crop(t: torch.Tensor) -> torch.Tensor:  # (F, H, W, ch) -> (B, C, C, ch) float32
            return t[f, rows, cols].float()

        if self.noisy is not None:
            seed = draws["seed"].to(dev, non_blocking=True)
            noisy = self.noisy[f, seed[:, None, None], rows, cols].float()
        else:
            noisy = draws["noisy"].to(dev, non_blocking=True).float()
        albedo = crop(self.albedo)
        ref = crop(self.ref)

        noisy = torch.clamp_max(noisy, self.firefly_clamp)
        ref = torch.clamp_max(ref, self.firefly_clamp)
        if self.demodulate:
            colour = noisy / (albedo + ALBEDO_EPS)
            target = ref / (albedo + ALBEDO_EPS)
        else:
            colour, target = noisy, ref
        if self.colour_scaling:
            scale = draws["scale"].to(dev, non_blocking=True)[:, None, None, :]  # linear, before encoding
            colour = colour * scale
            target = target * scale
        parts = [encode_colour(colour, self.input_transform)]
        if self.normal is not None:
            parts.append(crop(self.normal))
        if self.depth is not None:
            depth = crop(self.depth)
            if self.depth_scales is not None:
                depth = depth / self.depth_scales[frame][:, None, None, None]
            parts.append(depth)

        # NHWC -> NCHW, then the same rotations and flips as MemmapCropDataset.
        batch = {
            "input": torch.cat(parts, dim=-1).permute(0, 3, 1, 2),
            "target": target.permute(0, 3, 1, 2),
            "albedo": albedo.permute(0, 3, 1, 2),
        }
        # Group by rotation on the host copy of the draws, so no step waits on the GPU.
        rotation = draws["rotation"]
        groups = [(k, (rotation == k).nonzero().flatten().to(dev, non_blocking=True))
                  for k in (1, 2, 3) if bool((rotation == k).any())]
        flip_w = draws["flip_w"].to(dev, non_blocking=True)[:, None, None, None]
        flip_h = draws["flip_h"].to(dev, non_blocking=True)[:, None, None, None]
        for name, t in batch.items():
            t = t.contiguous()
            for k, chosen in groups:
                t[chosen] = torch.rot90(t[chosen], k, dims=(2, 3))
            t = torch.where(flip_w, t.flip(3), t)
            t = torch.where(flip_h, t.flip(2), t)
            batch[name] = t
        return batch


def _free_vram(device: torch.device) -> int:
    free, _ = torch.cuda.mem_get_info(device)
    return int(free)
