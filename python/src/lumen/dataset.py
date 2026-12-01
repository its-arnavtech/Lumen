"""PyTorch random-crop dataset backed by Lumen memmaps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import depth_scale_np, encode_colour_np


class MemmapCropDataset(Dataset):
    """Random 128x128-style crops from converted Lumen data.

    Inputs are demodulated noisy colour (3), normal (3), and depth (1) by default.
    Targets are demodulated reference colour. Albedo remains available for
    remodulation. In training mode each draw chooses a random frame, noisy seed,
    crop, rotation, flip, and colour scale. In evaluation mode seed 0 and a center
    crop are used for deterministic validation.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        crop_size: int = 128,
        training: bool = True,
        seed: int = 0,
        use_normal: bool = True,
        use_depth: bool = True,
        demodulate: bool = True,
        firefly_clamp: float = 10.0,
        colour_scaling: bool = True,
        pairs_per_frame: int | None = None,
        input_transform: str = "none",
        depth_normalize: bool = False,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.crop_size = int(crop_size)
        self.training = training
        self.use_normal = use_normal
        self.use_depth = use_depth
        self.demodulate = demodulate
        self.firefly_clamp = float(firefly_clamp)
        self.colour_scaling = colour_scaling
        self.input_transform = (input_transform or "none").lower()
        self.depth_normalize = bool(depth_normalize)
        self.base_seed = seed
        self.rng = np.random.default_rng(seed)

        with (self.root / "index.json").open("r", encoding="utf-8") as stream:
            self.index: dict[str, Any] = json.load(stream)
        if split not in self.index["splits"]:
            raise KeyError(f"split {split!r} not present in {self.root / 'index.json'}")
        self.entries = self.index["splits"][split]["frames"]
        if not self.entries:
            raise ValueError(f"split {split!r} contains no frames")
        self._files = self.index["splits"][split]["files"]
        self._open()
        self.seeds = self.index["seeds"]
        # Per-frame depth scale from the full frame, so crops are normalised the way whole frames
        # are at inference time.
        self.depth_scales = (
            np.array([depth_scale_np(np.asarray(self.depth[i])) for i in range(self.depth.shape[0])], np.float32)
            if self.depth_normalize
            else None
        )
        self.pairs_per_frame = pairs_per_frame or len(self.seeds)

    _ARRAYS = ("noisy", "albedo", "normal", "depth", "ref")

    def _open(self) -> None:
        for name in self._ARRAYS:
            setattr(self, name, np.load(self.root / self._files[name], mmap_mode="r"))

    def __getstate__(self) -> dict[str, Any]:
        # DataLoader workers are spawned processes on Windows and macOS: pickling an np.memmap copies the
        # whole array (6 GB of noisy frames for dataset v1), which is slow and fails for large splits.
        # Send the file names instead and reopen the memmaps in the worker.
        state = self.__dict__.copy()
        for name in self._ARRAYS:
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._open()

    def __len__(self) -> int:
        if not self.training:
            return len(self.entries)
        return len(self.entries) * self.pairs_per_frame

    @property
    def input_channels(self) -> int:
        return 3 + (3 if self.use_normal else 0) + (1 if self.use_depth else 0)

    def _select(self, index: int, rng: np.random.Generator) -> tuple[int, int]:
        if self.training:
            frame_position = int(rng.integers(0, len(self.entries)))
            seed_index = int(rng.integers(0, len(self.seeds)))
        else:
            frame_position = index % len(self.entries)
            seed_index = 0
        return frame_position, seed_index

    def _crop_origin(self, height: int, width: int, rng: np.random.Generator) -> tuple[int, int]:
        max_y = height - self.crop_size
        max_x = width - self.crop_size
        if max_y < 0 or max_x < 0:
            raise ValueError(
                f"crop_size {self.crop_size} exceeds frame shape {(height, width)}; pad or resize first"
            )
        if self.training:
            y = int(rng.integers(0, max_y + 1)) if max_y else 0
            x = int(rng.integers(0, max_x + 1)) if max_x else 0
        else:
            y = max_y // 2
            x = max_x // 2
        return y, x

    def _slice(self, array: np.ndarray, frame_index: int, y: int, x: int) -> np.ndarray:
        return np.asarray(
            array[frame_index, y : y + self.crop_size, x : x + self.crop_size], dtype=np.float32
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.training:
            rng = np.random.default_rng([self.base_seed, index, torch.initial_seed() % (2**31)])
        else:
            rng = np.random.default_rng([self.base_seed, index])
        frame_position, seed_index = self._select(index, rng)
        height, width = self.albedo.shape[1:3]
        y, x = self._crop_origin(height, width, rng)

        noisy = np.asarray(
            self.noisy[
                frame_position,
                seed_index,
                y : y + self.crop_size,
                x : x + self.crop_size,
            ],
            dtype=np.float32,
        )
        albedo = self._slice(self.albedo, frame_position, y, x)
        normal = self._slice(self.normal, frame_position, y, x)
        depth = self._slice(self.depth, frame_position, y, x)
        if self.depth_scales is not None:
            depth = depth / self.depth_scales[frame_position]
        ref = self._slice(self.ref, frame_position, y, x)

        noisy = np.minimum(noisy, self.firefly_clamp)
        ref = np.minimum(ref, self.firefly_clamp)
        if self.demodulate:
            colour = noisy / (albedo + 1e-3)
            target = ref / (albedo + 1e-3)
        else:
            colour = noisy
            target = ref
        if self.training and self.colour_scaling:
            # Scale linear radiance before any encoding: the target stays linear.
            scale = rng.uniform(0.8, 1.2, size=(1, 1, 3)).astype(np.float32)
            colour = colour * scale
            target = target * scale
        colour = encode_colour_np(colour, self.input_transform)

        parts = [colour]
        if self.use_normal:
            parts.append(normal)
        if self.use_depth:
            parts.append(depth)
        input_image = np.concatenate(parts, axis=-1)

        if self.training:
            rotations = int(rng.integers(0, 4))
            if rotations:
                input_image = np.rot90(input_image, rotations, axes=(0, 1))
                target = np.rot90(target, rotations, axes=(0, 1))
                albedo = np.rot90(albedo, rotations, axes=(0, 1))
            if bool(rng.integers(0, 2)):
                input_image = input_image[:, ::-1, :]
                target = target[:, ::-1, :]
                albedo = albedo[:, ::-1, :]
            if bool(rng.integers(0, 2)):
                input_image = input_image[::-1, :, :]
                target = target[::-1, :, :]
                albedo = albedo[::-1, :, :]

        input_tensor = torch.from_numpy(np.ascontiguousarray(input_image.transpose(2, 0, 1)))
        target_tensor = torch.from_numpy(np.ascontiguousarray(target.transpose(2, 0, 1)))
        albedo_tensor = torch.from_numpy(np.ascontiguousarray(albedo.transpose(2, 0, 1)))

        return {
            "input": input_tensor.float(),
            "target": target_tensor.float(),
            "albedo": albedo_tensor.float(),
        }
