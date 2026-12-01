"""Manifest helpers shared by the validator, converter, inference, evaluation and baselines.

Two manifest forms satisfy data contract v1 (docs/DATA_CONTRACT.md):

* the **list form**: ``scenes`` maps each split to scene names and ``frames`` maps each scene to a list
  of frame ids (``"0000"``, ...). Every scene belongs to exactly one split.
* the **renderer form** written by ``tools/make_dataset.py``: ``frames`` maps each scene to a frame
  *count* and the optional ``splits`` maps each split to ``{"scene": name, "frames": [lo, hi)}``
  ranges, so one scene can be cut into train and held-out views (the PoC toy set does this).

Every consumer goes through :func:`split_frames` so both forms behave the same everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SPLITS = ("train", "val", "test")


def load_manifest(root: str | Path) -> dict[str, Any]:
    return json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))


def frame_id(frame: int | str) -> str:
    """Directory name of a frame: integers are zero-padded to four digits, strings pass through."""
    if isinstance(frame, int):
        return f"{frame:04d}"
    text = str(frame)
    return f"{int(text):04d}" if text.isdigit() and len(text) < 4 else text


def scene_frames(manifest: dict[str, Any], scene: str) -> list[str]:
    """All frame ids of ``scene`` (count or list form)."""
    frames = manifest.get("frames", {}).get(scene)
    if frames is None:
        return []
    if isinstance(frames, int):
        return [frame_id(i) for i in range(frames)]
    return [frame_id(f) for f in frames]


def split_names(manifest: dict[str, Any]) -> list[str]:
    names = list(manifest.get("splits", {}) or manifest.get("scenes", {}))
    return [s for s in SPLITS if s in names] + [s for s in names if s not in SPLITS]


def split_frames(manifest: dict[str, Any], split: str) -> list[tuple[str, str]]:
    """``(scene, frame_id)`` for every frame of ``split``, in manifest order."""
    ranges = (manifest.get("splits") or {}).get(split)
    out: list[tuple[str, str]] = []
    if ranges is not None:
        for entry in ranges:
            scene = entry["scene"]
            lo, hi = (int(v) for v in entry["frames"])
            for fid in scene_frames(manifest, scene):
                if fid.isdigit() and lo <= int(fid) < hi:
                    out.append((scene, fid))
        return out
    for scene in manifest.get("scenes", {}).get(split, []):
        out.extend((scene, fid) for fid in scene_frames(manifest, scene))
    return out


def split_scenes(manifest: dict[str, Any], split: str) -> list[str]:
    seen: list[str] = []
    for scene, _ in split_frames(manifest, split):
        if scene not in seen:
            seen.append(scene)
    return seen


def seeds(manifest: dict[str, Any]) -> list[int]:
    value = manifest["seeds"]
    return list(range(value)) if isinstance(value, int) else [int(s) for s in value]


def commit(manifest: dict[str, Any]) -> str | None:
    return manifest.get("commit_hash") or manifest.get("commit")
