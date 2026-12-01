"""Procedural synthetic smoke dataset generator.

This is not renderer output and must not be reported as PoC/final Monte Carlo data.
It exists so data, training, inference, and evaluation code can be exercised before
Arnav's renderer lands.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from .exr import write_exr
from .train import git_commit


def frame_arrays(
    width: int, height: int, scene_offset: float, frame_index: int, seed: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height, dtype=np.float32),
        np.linspace(-1.0, 1.0, width, dtype=np.float32),
        indexing="ij",
    )
    phase = frame_index * 0.11 + scene_offset
    albedo = np.stack(
        [
            0.55 + 0.35 * np.sin(2.2 * xx + phase),
            0.55 + 0.30 * np.cos(2.0 * yy - phase),
            0.55 + 0.25 * np.sin(1.4 * (xx + yy)),
        ],
        axis=-1,
    )
    albedo += rng.normal(0.0, 0.015, size=albedo.shape).astype(np.float32)
    albedo = np.clip(albedo, 0.05, 0.95).astype(np.float32)
    nx = 0.3 * np.sin(xx * 2.0 + phase)
    ny = 0.3 * np.cos(yy * 2.0 - phase)
    nz = np.ones_like(nx)
    normal = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    depth = (2.0 + 0.35 * xx + 0.2 * yy + 0.03 * frame_index).astype(np.float32)[:, :, None]
    light = 0.35 + 0.55 * np.exp(-((xx - 0.2 * np.sin(phase)) ** 2 + (yy + 0.15) ** 2) * 2.0)
    ref = albedo * light[:, :, None] + 0.025
    return {"albedo": albedo, "normal": normal, "depth": depth, "ref": ref.astype(np.float32)}


def make_noisy(ref: np.ndarray, seed: int, amount: float = 0.55) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.gamma(shape=1.0 / amount, scale=amount, size=ref.shape).astype(np.float32)
    noise /= float(np.mean(noise))
    return np.maximum(ref * noise, 0.0).astype(np.float32)


def generate_dataset(
    output: str | Path,
    width: int = 64,
    height: int = 64,
    frames_per_scene: int = 4,
    seeds: int = 8,
    force: bool = False,
) -> Path:
    output = Path(output)
    if output.exists():
        if not force:
            raise FileExistsError(f"{output} exists; pass --force")
        shutil.rmtree(output)
    scenes = {"train": ["synthetic_s1", "synthetic_s2"], "val": [], "test": ["synthetic_s4"]}
    frame_names = [f"{index:04d}" for index in range(frames_per_scene)]
    manifest_frames: dict[str, list[str]] = {}
    for scene_index, scene in enumerate(sum(scenes.values(), [])):
        manifest_frames[scene] = frame_names
        for frame_index, frame in enumerate(frame_names):
            frame_dir = output / scene / frame
            frame_dir.mkdir(parents=True, exist_ok=True)
            arrays = frame_arrays(
                width, height, scene_index * 0.7, frame_index, seed=900 + frame_index
            )
            write_exr(frame_dir / "albedo.exr", arrays["albedo"])
            write_exr(frame_dir / "normal.exr", arrays["normal"])
            write_exr(frame_dir / "depth.exr", arrays["depth"])
            write_exr(frame_dir / "ref.exr", arrays["ref"])
            for noise_seed in range(seeds):
                noisy = make_noisy(
                    arrays["ref"], seed=1000 * scene_index + 17 * noise_seed + frame_index
                )
                write_exr(frame_dir / f"beauty_s{noise_seed}.exr", noisy)
    manifest = {
        "schema_version": 1,
        "resolution": [width, height],
        "noisy_spp": 1,
        "ref_spp": 2048,
        "seeds": list(range(seeds)),
        "scenes": scenes,
        "frames": manifest_frames,
        "commit_hash": git_commit(),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--frames-per-scene", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    try:
        path = generate_dataset(
            args.output,
            width=args.width,
            height=args.height,
            frames_per_scene=args.frames_per_scene,
            seeds=args.seeds,
            force=args.force,
        )
    except Exception as exc:
        print(f"synthetic generation failed: {exc}", file=sys.stderr)
        return 1
    print(f"wrote synthetic smoke dataset to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
