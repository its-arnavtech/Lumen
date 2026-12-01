"""Evaluation harness: PSNR, SSIM, RMSE, runtime metadata, and CSV output."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .exr import read_exr
from .metrics import gamma_encode, psnr, rmse, ssim
from .train import git_commit


def _tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.astype(np.float32).transpose(2, 0, 1)).unsqueeze(0)


def image_metrics(prediction: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    pred = _tensor(prediction)
    ref = _tensor(reference)
    pred_gamma = gamma_encode(pred)
    ref_gamma = gamma_encode(ref)
    return {
        "psnr_linear": float(psnr(pred, ref, data_range=1.0).cpu()),
        "ssim_linear": float(ssim(pred, ref, data_range=1.0).cpu()),
        "rmse_linear": float(rmse(pred, ref).cpu()),
        "psnr_gamma": float(psnr(pred_gamma, ref_gamma, data_range=1.0).cpu()),
        "ssim_gamma": float(ssim(pred_gamma, ref_gamma, data_range=1.0).cpu()),
        "rmse_gamma": float(rmse(pred_gamma, ref_gamma).cpu()),
    }


def parse_method(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, path = value.split("=", 1)
        return name, Path(path)
    path = Path(value)
    return path.name, path


def evaluate_dataset(
    dataset_root: str | Path,
    methods: dict[str, Path],
    split: str = "test",
    output: str | Path | None = None,
    filename: str = "denoised_s0.exr",
    include_noisy: bool = True,
) -> list[dict[str, object]]:
    dataset_root = Path(dataset_root)
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    scenes = manifest["scenes"].get(split, [])
    for scene in scenes:
        for frame in manifest["frames"].get(scene, []):
            frame_dir = dataset_root / scene / frame
            reference = read_exr(frame_dir / "ref.exr").astype(np.float32)
            candidates: dict[str, np.ndarray] = {}
            if include_noisy:
                candidates["noisy"] = read_exr(frame_dir / "beauty_s0.exr").astype(np.float32)
            for method, root in methods.items():
                path = root / scene / frame / filename
                if not path.is_file():
                    rows.append(
                        {
                            "method": method,
                            "split": split,
                            "scene": scene,
                            "frame": frame,
                            "status": "missing",
                            "path": str(path),
                            "commit_hash": git_commit(),
                        }
                    )
                    continue
                candidates[method] = read_exr(path).astype(np.float32)
            for method, prediction in candidates.items():
                if prediction.shape != reference.shape:
                    rows.append(
                        {
                            "method": method,
                            "split": split,
                            "scene": scene,
                            "frame": frame,
                            "status": "shape_mismatch",
                            "commit_hash": git_commit(),
                        }
                    )
                    continue
                metrics = image_metrics(prediction, reference)
                rows.append(
                    {
                        "method": method,
                        "split": split,
                        "scene": scene,
                        "frame": frame,
                        "status": "ok",
                        **metrics,
                        "commit_hash": git_commit(),
                    }
                )
    if output:
        write_csv(rows, output)
    return rows


def write_csv(rows: list[dict[str, object]], output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}) or ["status"]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        grouped.setdefault((str(row["method"]), str(row["split"])), []).append(row)
    summary = []
    for (method, split), items in sorted(grouped.items()):
        out: dict[str, object] = {"method": method, "split": split, "frames": len(items)}
        for key in ("psnr_linear", "ssim_linear", "rmse_linear", "psnr_gamma", "ssim_gamma"):
            values = [float(item[key]) for item in items]
            out[f"{key}_mean"] = float(np.mean(values))
            out[f"{key}_min"] = float(np.min(values))
            out[f"{key}_max"] = float(np.max(values))
        summary.append(out)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument(
        "--methods",
        nargs="*",
        default=[],
        help="method root as path or name=path; files expected at <root>/<scene>/<frame>/denoised_s0.exr",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--filename", default="denoised_s0.exr")
    parser.add_argument("--no-noisy", action="store_true")
    args = parser.parse_args(argv)
    methods = dict(parse_method(value) for value in args.methods)
    rows = evaluate_dataset(
        args.dataset,
        methods,
        split=args.split,
        output=args.output,
        filename=args.filename,
        include_noisy=not args.no_noisy,
    )
    summary = summarize(rows)
    if args.summary_output:
        write_csv(summary, args.summary_output)
    print(json.dumps({"rows": len(rows), "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
