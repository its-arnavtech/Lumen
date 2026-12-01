"""Frame-directory helpers shared by the baselines (#19), the evaluation harness (#25) and the viewer (#26).

A dataset root holds `<scene>/<frame:04d>/{beauty_s<k>,albedo,normal,depth,ref}.exr` and, when it was made by
tools/make_dataset.py, a `manifest.json` with the splits. Method outputs sit in their own root, laid out as
`<root>/<scene>/<frame:04d>/denoised_s<k>.exr`, so a method directory can be compared against the reference of the
same frame. NumPy and the standard library only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

import lumen_exr

SEED_RE = re.compile(r"beauty_s(\d+)\.exr$")


def load_manifest(root: Path) -> dict | None:
    p = Path(root) / "manifest.json"
    return json.loads(p.read_text()) if p.is_file() else None


def _manifest_frames(manifest: dict, scene: str, lo: int, hi: int) -> list[int]:
    """Frame indices of `scene` in [lo, hi); `frames` is a count (make_dataset) or a list of ids (data contract)."""
    frames = manifest.get("frames", {}).get(scene)
    if isinstance(frames, list):
        ids = sorted(int(str(f)) for f in frames)
        return [i for i in ids if lo <= i < hi]
    n = int(frames) if frames is not None else hi
    return list(range(lo, min(hi, n)))


def list_frames(root: Path, split: str | None = None, scenes: list[str] | None = None,
                frame_range: tuple[int, int] | None = None) -> list[tuple[str, str, Path]]:
    """(scene, '0007', frame_dir) for every complete frame, filtered by split, scene names and [a, b) frame range.

    With a manifest and `split`, the split's scene/frame ranges are used. Without one, every `<scene>/<frame>`
    directory that holds a frame.json (or at least a ref.exr) is listed and `split` must be None.
    """
    root = Path(root)
    manifest = load_manifest(root)
    out: list[tuple[str, str, Path]] = []
    if split is not None:
        if manifest is None:
            raise SystemExit(f"{root}: no manifest.json, so --split {split} is unknown; drop --split or add a manifest")
        ranges = manifest.get("splits", {}).get(split)
        if ranges is None:  # scene-level split only
            ranges = [{"scene": s, "frames": [0, 10 ** 9]} for s in manifest.get("scenes", {}).get(split, [])]
        if not ranges:
            raise SystemExit(f"{root}: manifest has no split '{split}' (has {sorted(manifest.get('splits', {}))})")
        for r in ranges:
            for i in _manifest_frames(manifest, r["scene"], int(r["frames"][0]), int(r["frames"][1])):
                out.append((r["scene"], f"{i:04d}", root / r["scene"] / f"{i:04d}"))
    else:
        for sd in sorted(p for p in root.iterdir() if p.is_dir()):
            for fd in sorted(p for p in sd.iterdir() if p.is_dir() and p.name.isdigit()):
                if (fd / "frame.json").is_file() or (fd / "ref.exr").is_file():
                    out.append((sd.name, fd.name, fd))
    if scenes:
        out = [t for t in out if t[0] in scenes]
    if frame_range:
        out = [t for t in out if frame_range[0] <= int(t[1]) < frame_range[1]]
    return [t for t in out if t[2].is_dir()]


def noisy_seeds(frame_dir: Path) -> list[int]:
    return sorted(int(m.group(1)) for p in Path(frame_dir).glob("beauty_s*.exr") if (m := SEED_RE.search(p.name)))


def read_guides(frame_dir: Path) -> dict[str, np.ndarray]:
    """albedo (H,W,3), normal (H,W,3), depth (H,W), all float32."""
    d = Path(frame_dir)
    return {"albedo": lumen_exr.read_rgb(d / "albedo.exr").astype(np.float32),
            "normal": lumen_exr.read_rgb(d / "normal.exr").astype(np.float32),
            "depth": lumen_exr.read_channel(d / "depth.exr").astype(np.float32)}


def read_json(path: Path) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else None
