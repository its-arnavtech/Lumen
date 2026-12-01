"""Convert contract EXR datasets to per-split float16 NumPy memmaps."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from .validate import validate_dataset

MEMMAP_VERSION = 1
FIELDS = ("noisy", "albedo", "normal", "depth", "ref")


def _write_memmap(path: Path, shape: tuple[int, ...]) -> np.ndarray:
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)


def convert_dataset(source: str | Path, output: str | Path, force: bool = False) -> dict:
    """Convert a valid dataset and return the written index dictionary."""

    source = Path(source)
    output = Path(output)
    validation = validate_dataset(source)
    if not validation.ok:
        raise ValueError("source dataset failed validation: " + "; ".join(validation.errors[:5]))
    if output.exists():
        if not force:
            raise FileExistsError(f"{output} exists; pass force=True or --force to replace it")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    width, height = manifest["resolution"]
    seeds = manifest["seeds"]
    index = {
        "memmap_version": MEMMAP_VERSION,
        "source_manifest": "manifest.json",
        "resolution": [width, height],
        "seeds": seeds,
        "dtype": "float16",
        "splits": {},
    }

    # Copying the manifest keeps the conversion self-describing and preserves spp,
    # renderer commit hash, and split ownership without a second source checkout.
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for split, scenes in manifest["scenes"].items():
        frame_refs: list[tuple[str, str]] = []
        for scene in scenes:
            for frame in manifest["frames"][scene]:
                frame_refs.append((scene, frame))
        frame_count = len(frame_refs)
        arrays = {
            "noisy": _write_memmap(
                output / f"{split}_noisy.npy", (frame_count, len(seeds), height, width, 3)
            ),
            "albedo": _write_memmap(
                output / f"{split}_albedo.npy", (frame_count, height, width, 3)
            ),
            "normal": _write_memmap(
                output / f"{split}_normal.npy", (frame_count, height, width, 3)
            ),
            "depth": _write_memmap(output / f"{split}_depth.npy", (frame_count, height, width, 1)),
            "ref": _write_memmap(output / f"{split}_ref.npy", (frame_count, height, width, 3)),
        }
        entries = []
        from .exr import read_exr

        for frame_index, (scene, frame) in enumerate(frame_refs):
            frame_dir = source / scene / frame
            for seed_index, seed in enumerate(seeds):
                arrays["noisy"][frame_index, seed_index] = read_exr(
                    frame_dir / f"beauty_s{seed}.exr"
                )
            arrays["albedo"][frame_index] = read_exr(frame_dir / "albedo.exr")
            arrays["normal"][frame_index] = read_exr(frame_dir / "normal.exr")
            arrays["depth"][frame_index] = read_exr(frame_dir / "depth.exr")
            arrays["ref"][frame_index] = read_exr(frame_dir / "ref.exr")
            entries.append({"scene": scene, "frame": frame, "index": frame_index})
        for array in arrays.values():
            array.flush()
        index["splits"][split] = {
            "frames": entries,
            "files": {field: f"{split}_{field}.npy" for field in FIELDS},
        }

    index_path = output / "index.json"
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--force", action="store_true", help="replace an existing output directory")
    args = parser.parse_args(argv)
    try:
        index = convert_dataset(args.source, args.output, force=args.force)
    except Exception as exc:
        print(f"conversion failed: {exc}", file=sys.stderr)
        return 1
    counts = {split: len(data["frames"]) for split, data in index["splits"].items()}
    print(json.dumps({"ok": True, "frames": counts}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
