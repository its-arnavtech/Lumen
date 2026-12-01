"""Dataset manifest and file validator for Lumen data contract v1."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from .exr import EXRError, read_exr
from .manifest import seeds as manifest_seeds
from .manifest import split_frames, split_names


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)
    checked_files: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    def add(self, message: str) -> None:
        self.errors.append(message)


def load_schema() -> dict[str, Any]:
    resource = resources.files("lumen").joinpath("manifest.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _check_range(
    result: ValidationResult,
    path: Path,
    image: np.ndarray,
    minimum: float | None,
    maximum: float | None,
) -> None:
    finite = np.isfinite(image)
    if not bool(np.all(finite)):
        result.add(f"{path}: contains NaN or Inf")
        return
    if minimum is not None and float(np.min(image)) < minimum:
        result.add(f"{path}: minimum {float(np.min(image)):.6g} below allowed minimum {minimum}")
    if maximum is not None and float(np.max(image)) > maximum:
        result.add(f"{path}: maximum {float(np.max(image)):.6g} above allowed maximum {maximum}")


def _check_image(
    result: ValidationResult,
    path: Path,
    expected_shape: tuple[int, int, int],
    minimum: float | None,
    maximum: float | None,
) -> None:
    if not path.is_file():
        result.add(f"{path}: missing file")
        return
    try:
        image = read_exr(path)
    except (EXRError, OSError, ValueError) as exc:
        result.add(f"{path}: unreadable EXR: {exc}")
        return
    result.checked_files += 1
    if image.shape != expected_shape:
        result.add(f"{path}: shape {image.shape}, expected {expected_shape}")
        return
    if image.dtype != np.float16:
        result.add(f"{path}: dtype {image.dtype}, expected float16")
    _check_range(result, path, image, minimum, maximum)


def validate_dataset(root: str | Path) -> ValidationResult:
    """Validate a dataset directory against manifest schema v1 and file semantics."""

    root = Path(root)
    result = ValidationResult()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        result.add(f"{manifest_path}: missing manifest")
        return result

    try:
        manifest = load_json(manifest_path)
    except (OSError, json.JSONDecodeError) as exc:
        result.add(f"{manifest_path}: invalid JSON: {exc}")
        return result

    try:
        jsonschema.validate(manifest, load_schema())
    except jsonschema.ValidationError as exc:
        result.add(f"{manifest_path}: schema violation at {list(exc.absolute_path)}: {exc.message}")
        return result

    width, height = manifest["resolution"]
    # Frame-level split check: a scene may be cut into several splits by frame range
    # (renderer form), but no frame may belong to two splits.
    owner: dict[tuple[str, str], str] = {}
    for split in split_names(manifest):
        frames = split_frames(manifest, split)
        # An empty split is fine (a held-out-only dataset has no train/val); frame ranges that
        # select nothing are a mistake.
        if not frames and (manifest.get("splits") or {}).get(split):
            result.add(f"manifest: split {split!r} lists frame ranges that select no frames")
        for key in frames:
            if key in owner and owner[key] != split:
                result.add(
                    f"manifest: frame {key[0]}/{key[1]} appears in both {owner[key]} and {split}"
                )
            owner.setdefault(key, split)

    assigned = {scene for scene, _ in owner}
    for split in manifest["scenes"]:
        for scene in manifest["scenes"][split]:
            if scene not in manifest["frames"]:
                result.add(f"manifest: no frame list for scene {scene!r}")
    for scene in manifest["frames"]:
        if scene not in assigned:
            result.add(f"manifest: frame list exists for unassigned scene {scene!r}")

    seeds = manifest_seeds(manifest)
    for scene, frame in sorted(owner):
        frame_dir = root / scene / frame
        for seed in seeds:
            _check_image(
                result,
                frame_dir / f"beauty_s{seed}.exr",
                (height, width, 3),
                0.0,
                None,
            )
        _check_image(result, frame_dir / "albedo.exr", (height, width, 3), 0.0, 1.0)
        _check_image(result, frame_dir / "normal.exr", (height, width, 3), -1.0, 1.0)
        _check_image(result, frame_dir / "depth.exr", (height, width, 1), 0.0, None)
        _check_image(result, frame_dir / "ref.exr", (height, width, 3), 0.0, None)

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="dataset root containing manifest.json")
    parser.add_argument("--json", action="store_true", help="print machine-readable result")
    args = parser.parse_args(argv)

    result = validate_dataset(args.dataset)
    payload = {
        "ok": result.ok,
        "checked_files": result.checked_files,
        "errors": result.errors,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        if result.ok:
            print(f"dataset valid: {result.checked_files} files checked")
        else:
            print(
                f"dataset invalid: {len(result.errors)} error(s), {result.checked_files} files checked"
            )
            for error in result.errors:
                print(f"ERROR {error}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
