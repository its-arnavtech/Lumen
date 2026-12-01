"""Write a dependency-free SVG training/validation curve from validation_log.csv."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path


def points(values: list[float], x0: float, y0: float, width: float, height: float) -> str:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return ""
    lo, hi = min(finite), max(finite)
    span = hi - lo or 1.0
    coords = []
    for index, value in enumerate(values):
        if not math.isfinite(value):
            continue
        x = x0 + width * index / max(len(values) - 1, 1)
        y = y0 + height - height * (value - lo) / span
        coords.append(f"{x:.1f},{y:.1f}")
    return " ".join(coords)


def plot_training(log_csv: str | Path, output: str | Path) -> None:
    with Path(log_csv).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("validation log is empty")
    losses = [float(row["train_loss"]) for row in rows]
    psnrs = [float(row["val_psnr"]) for row in rows]
    epochs = [row["epoch"] for row in rows]
    loss_points = points(losses, 60, 30, 520, 150)
    psnr_points = points(psnrs, 60, 230, 520, 150)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="620" height="420" viewBox="0 0 620 420">
  <rect width="100%" height="100%" fill="white"/>
  <text x="60" y="20" font-family="monospace" font-size="14">Training loss (epochs {epochs[0]}–{epochs[-1]})</text>
  <rect x="60" y="30" width="520" height="150" fill="none" stroke="#999"/>
  <polyline points="{loss_points}" fill="none" stroke="#d62728" stroke-width="2"/>
  <text x="60" y="220" font-family="monospace" font-size="14">Validation PSNR (dB)</text>
  <rect x="60" y="230" width="520" height="150" fill="none" stroke="#999"/>
  <polyline points="{psnr_points}" fill="none" stroke="#1f77b4" stroke-width="2"/>
  <text x="60" y="405" font-family="monospace" font-size="11">Raw data: {log_csv}</text>
</svg>
"""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plot_training(args.log_csv, args.output)
    except Exception as exc:
        print(f"plot failed: {exc}", file=sys.stderr)
        return 1
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
