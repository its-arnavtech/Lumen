"""Run classical comparison baselines over a dataset split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .baselines import classical_baselines
from .exr import read_exr, write_exr


def run_baselines_split(
    dataset_root: str | Path,
    split: str,
    output_root: str | Path,
    seed: int = 0,
) -> dict[str, int]:
    dataset_root = Path(dataset_root)
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for scene in manifest["scenes"].get(split, []):
        for frame in manifest["frames"][scene]:
            frame_dir = dataset_root / scene / frame
            noisy = read_exr(frame_dir / f"beauty_s{seed}.exr").astype("float32")
            normal = read_exr(frame_dir / "normal.exr").astype("float32")
            depth = read_exr(frame_dir / "depth.exr").astype("float32")
            outputs = classical_baselines(noisy, normal, depth)
            for method, image in outputs.items():
                out_dir = Path(output_root) / method / scene / frame
                out_dir.mkdir(parents=True, exist_ok=True)
                write_exr(out_dir / f"denoised_s{seed}.exr", image)
                counts[method] = counts.get(method, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        counts = run_baselines_split(args.dataset, args.split, args.output, seed=args.seed)
    except Exception as exc:
        print(f"baseline run failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"frames_per_method": counts}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
