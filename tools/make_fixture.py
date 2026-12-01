#!/usr/bin/env python3
"""Generate the committed two-frame, 32x32 contract fixture."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from lumen.exr import write_exr


def commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def make_frame(frame_index: int, seed_count: int = 8) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1000 + frame_index)
    y, x = np.meshgrid(
        np.linspace(-1.0, 1.0, 32, dtype=np.float32),
        np.linspace(-1.0, 1.0, 32, dtype=np.float32),
        indexing="ij",
    )
    albedo = np.stack(
        [
            0.55 + 0.35 * x,
            0.55 + 0.25 * y,
            0.65 - 0.20 * x * y,
        ],
        axis=-1,
    ).astype(np.float32)
    albedo = np.clip(albedo, 0.05, 0.95)
    normal = np.stack([0.25 * x, 0.25 * y, np.ones_like(x)], axis=-1).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    depth = (2.0 + 0.2 * x + 0.1 * y + frame_index * 0.03).astype(np.float32)[
        :, :, None
    ]
    illumination = (0.45 + 0.35 * (x + 1.0) + 0.15 * (y + 1.0)).astype(np.float32)
    ref = albedo * illumination[:, :, None] + 0.03
    noisy = []
    for seed in range(seed_count):
        noise = rng.normal(0.0, 0.16, size=ref.shape).astype(np.float32)
        noisy.append(np.maximum(ref * (1.0 + noise), 0.0))
    return {
        "albedo": albedo,
        "normal": normal,
        "depth": depth,
        "ref": ref,
        "noisy": noisy,
    }


def main() -> None:
    root = Path("data/fixtures/tiny")
    if root.exists():
        shutil.rmtree(root)
    scene = "toy"
    frames = ["0000", "0001"]
    for frame_index, frame in enumerate(frames):
        frame_dir = root / scene / frame
        frame_dir.mkdir(parents=True, exist_ok=True)
        data = make_frame(frame_index)
        write_exr(frame_dir / "albedo.exr", data["albedo"])
        write_exr(frame_dir / "normal.exr", data["normal"])
        write_exr(frame_dir / "depth.exr", data["depth"])
        write_exr(frame_dir / "ref.exr", data["ref"])
        for seed, image in enumerate(data["noisy"]):
            write_exr(frame_dir / f"beauty_s{seed}.exr", image)
    manifest = {
        "schema_version": 1,
        "resolution": [32, 32],
        "noisy_spp": 1,
        "ref_spp": 2048,
        "seeds": list(range(8)),
        "scenes": {"train": [scene], "val": [], "test": []},
        "frames": {scene: frames},
        "commit_hash": commit_hash(),
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
