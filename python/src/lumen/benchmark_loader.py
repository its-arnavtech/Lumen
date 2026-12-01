"""Benchmark random crop throughput for a converted memmap dataset."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from torch.utils.data import DataLoader

from .dataset import MemmapCropDataset


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def benchmark_loader(
    root: str | Path,
    split: str = "train",
    crop_size: int = 128,
    batch_size: int = 16,
    workers: int = 0,
    seconds: float = 5.0,
    input_transform: str = "log1p",
    depth_normalize: bool = True,
) -> dict:
    dataset = MemmapCropDataset(
        root,
        split=split,
        crop_size=crop_size,
        training=True,
        input_transform=input_transform,
        depth_normalize=depth_normalize,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=workers > 0,
    )
    # Worker start-up (process spawn on Windows takes seconds) is timed separately: the first batch
    # is fetched before the throughput clock starts.
    started = time.perf_counter()
    iterator = iter(loader)
    next(iterator)
    startup = time.perf_counter() - started
    crops = 0
    batches = 0
    start = time.perf_counter()
    deadline = start + seconds
    while time.perf_counter() < deadline:
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batches += 1
        crops += int(batch["input"].shape[0])
    elapsed = time.perf_counter() - start
    return {
        "crops": crops,
        "batches": batches,
        "seconds": elapsed,
        "crops_per_second": crops / elapsed if elapsed else 0.0,
        "startup_seconds": startup,
        "input_transform": input_transform,
        "depth_normalize": depth_normalize,
        "batch_size": batch_size,
        "workers": workers,
        "crop_size": crop_size,
        "split": split,
        "commit_hash": git_commit(),
        "platform": platform.platform(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", default="train")
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = benchmark_loader(
        args.root,
        split=args.split,
        crop_size=args.crop_size,
        batch_size=args.batch_size,
        workers=args.workers,
        seconds=args.seconds,
    )
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
