"""Create a labelled noisy/baseline/ours/reference PNG contact sheet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .exr import read_exr


def tonemap(image: np.ndarray) -> np.ndarray:
    x = np.asarray(image, dtype=np.float32)[:, :, :3]
    x = np.maximum(x, 0.0)
    high = float(np.percentile(x, 99.5))
    if high > 1e-8:
        x = x / high
    return np.clip(x ** (1.0 / 2.2), 0.0, 1.0)


def load_png_ready(path: Path) -> Image.Image:
    arr = (tonemap(read_exr(path)) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def make_contact_sheet(entries: list[tuple[str, Path]], output: str | Path) -> None:
    if not entries:
        raise ValueError("at least one image is required")
    images = [(label, load_png_ready(path)) for label, path in entries]
    width, height = images[0][1].size
    if any(image.size != (width, height) for _, image in images):
        raise ValueError("all images must have the same resolution")
    label_height = 22
    sheet = Image.new("RGB", (width * len(images), height + label_height), "black")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (label, image) in enumerate(images):
        x = index * width
        sheet.paste(image, (x, label_height))
        draw.text((x + 4, 4), label, fill=(255, 255, 255), font=font)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def parse_entry(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"image entry must be label=path, got {value!r}")
    label, path = value.split("=", 1)
    return label, Path(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entries", nargs="+", help="label=path to EXR images")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        make_contact_sheet([parse_entry(value) for value in args.entries], args.output)
    except Exception as exc:
        print(f"contact sheet failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
