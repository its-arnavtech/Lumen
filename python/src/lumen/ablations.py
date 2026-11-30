"""A1-A4 ablation runner, queue-script generator, and report collator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

from .train import load_config, train

VARIANTS = [
    "a1_colour_only",
    "a1_colour_normal",
    "a1_colour_normal_depth",
    "a2_demod_on",
    "a2_demod_off",
    "a3_gradient_on",
    "a3_gradient_off",
    "a4_width16",
    "a4_width32",
    "a4_width48",
]


def config_path(repo_root: Path, variant: str) -> Path:
    return repo_root / "configs" / "ablations" / f"{variant}.yaml"


def write_queue_scripts(repo_root: str | Path) -> list[Path]:
    """Write one shell job per ablation into ``jobs/pending``.

    The scripts are lexical in a sensible order: A1 first, then A2, then the more
    expendable A3/A4 runs (PDD compute-tight cut order).
    """

    repo_root = Path(repo_root)
    pending = repo_root / "jobs" / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    written = []
    for index, variant in enumerate(VARIANTS):
        path = pending / f"{index + 1:02d}_ablation_{variant}.sh"
        path.write_text(
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            f"lumen-train configs/ablations/{variant}.yaml\n",
            encoding="utf-8",
        )
        written.append(path)
    return written


def run_ablations(repo_root: str | Path, variants: list[str], smoke: bool = False) -> list[dict]:
    repo_root = Path(repo_root)
    results = []
    for variant in variants:
        overrides = None
        if smoke:
            overrides = {
                "data_root": "build/memmaps/tiny",
                "crop_size": 32,
                "batch_size": 2,
                "epochs": 1,
                "num_workers": 0,
                "device": "cpu",
                "amp": False,
                "channels_last": False,
                "max_train_batches": 1,
                "validation_batches": 1,
                "base_width": min(load_config(config_path(repo_root, variant)).base_width, 8),
            }
        config = load_config(config_path(repo_root, variant), overrides)
        results.append({"variant": variant, **train(config)})
    return results


def collect_results(output_root: str | Path) -> list[dict[str, object]]:
    rows = []
    for summary_path in sorted(Path(output_root).glob("*/training_summary.json")):
        variant = summary_path.parent.name
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        config_file = summary_path.parent / "config.resolved.yaml"
        config = (
            yaml.safe_load(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
        )
        rows.append(
            {
                "variant": variant,
                "best_val_psnr": summary.get("best_val_psnr"),
                "parameters": summary.get("parameters"),
                "peak_vram_gb": summary.get("peak_vram_gb"),
                "use_normal": config.get("use_normal"),
                "use_depth": config.get("use_depth"),
                "demodulate": config.get("demodulate"),
                "gradient_weight": config.get("gradient_weight"),
                "base_width": config.get("base_width"),
                "commit_hash": summary.get("commit_hash"),
            }
        )
    return rows


def write_report(rows: list[dict[str, object]], output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# A1-A4 ablation results",
        "",
        "| Variant | Inputs | Demodulated | Gradient weight | Base width | Parameters | Best val PSNR (dB) | Peak VRAM GB |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        inputs = "colour"
        if row.get("use_normal"):
            inputs += " + normal"
        if row.get("use_depth"):
            inputs += " + depth"
        lines.append(
            "| {variant} | {inputs} | {demod} | {grad} | {width} | {params} | {psnr} | {vram} |".format(
                variant=row["variant"],
                inputs=inputs,
                demod=row.get("demodulate"),
                grad=row.get("gradient_weight"),
                width=row.get("base_width"),
                params=row.get("parameters"),
                psnr=row.get("best_val_psnr"),
                vram=row.get("peak_vram_gb"),
            )
        )
    lines.extend(
        [
            "",
            "## Discussion",
            "",
            "A1 isolates whether normal and depth features improve validation quality beyond colour alone. A2 tests the D6 albedo-demodulation decision. A3 tests whether the edge-gradient loss improves structure without over-smoothing. A4 measures whether extra width justifies its training and inference cost. Rows with missing or non-finite PSNR indicate incomplete or failed queue jobs and must not be interpreted as negative evidence.",
            "",
            "If compute is tight, follow PDD section 7.6: cut A4 first, then A3, and retain the input/demodulation ablations because they directly affect the final model design.",
        ]
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(rows: list[dict[str, object]], output: str | Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row}) or ["variant"]
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--variants", nargs="*", default=VARIANTS)
    parser.add_argument("--write-queue", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run tiny CPU smoke versions")
    parser.add_argument("--collect", type=Path, help="collect training summaries under this root")
    parser.add_argument("--csv", type=Path, default=Path("results/ablations.csv"))
    parser.add_argument("--report", type=Path, default=Path("results/ABLATIONS.md"))
    args = parser.parse_args(argv)

    if args.write_queue:
        written = write_queue_scripts(args.repo_root)
        print(json.dumps({"queue_scripts": [str(path) for path in written]}, indent=2))
    if args.run:
        results = run_ablations(args.repo_root, args.variants, smoke=args.smoke)
        print(json.dumps({"completed": len(results)}, indent=2))
    if args.collect:
        rows = collect_results(args.collect)
        write_csv(rows, args.csv)
        write_report(rows, args.report)
        print(
            json.dumps(
                {"rows": len(rows), "csv": str(args.csv), "report": str(args.report)}, indent=2
            )
        )
    if not (args.write_queue or args.run or args.collect):
        parser.error("choose --write-queue, --run, or --collect")
    return 0


if __name__ == "__main__":
    sys.exit(main())
