#!/usr/bin/env python3
"""A1-A4 ablations (FR-14, issue #36): train each variant, then score it on the validation split with the
evaluation harness (remodulated gamma PSNR / SSIM, linear RMSE, synchronized denoise time).

    python tools/run_ablations.py                 # train what is missing, infer, evaluate, write the report
    python tools/run_ablations.py --report-only   # rebuild results/ablations/ from existing outputs

The training log's "best val PSNR" is not used for the comparison: it is measured on demodulated
targets, so it is not comparable between demodulation on and off (A2). Four of the ten configs in
configs/ablations/ are the same network (the baseline: colour + normal + depth, demodulated, gradient
loss, width 32); it is trained once and reported for each of them.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
BASELINE = "a1_colour_normal_depth"
SAME_AS_BASELINE = ("a2_demod_on", "a3_gradient_on", "a4_width32")
NOTES_HEADING = "## Reading the results"
VARIANTS = {  # variant -> (ablation, what changes)
    "a1_colour_only": ("A1 inputs", "colour only"),
    "a1_colour_normal": ("A1 inputs", "colour + normal"),
    BASELINE: ("A1-A4 baseline", "colour + normal + depth, demodulated, gradient loss, width 32"),
    "a2_demod_off": ("A2 demodulation", "no albedo demodulation"),
    "a3_gradient_off": ("A3 loss", "no gradient loss term"),
    "a4_width16": ("A4 width", "base width 16"),
    "a4_width48": ("A4 width", "base width 48"),
}


def run(cmd: list) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if subprocess.run([str(c) for c in cmd], cwd=REPO).returncode != 0:
        raise SystemExit(f"failed: {cmd}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "data/v1_lean", help="EXR dataset (for inference)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args(argv)
    methods = REPO / "outputs" / "ablations_methods"
    out = REPO / "results" / "ablations"

    if not a.report_only:
        for variant in a.variants:
            cfg_path = REPO / "configs" / "ablations" / f"{variant}.yaml"
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            run_dir = REPO / cfg["output_dir"]
            if not (run_dir / "training_summary.json").is_file():
                cmd = [sys.executable, "-m", "lumen.train", cfg_path]
                if (run_dir / "checkpoints" / "last.pt").is_file():
                    cmd += ["--resume", run_dir / "checkpoints" / "last.pt"]
                run(cmd)
            if not (methods / variant).is_dir():
                run([sys.executable, "-m", "lumen.infer", run_dir / "checkpoints" / "best.pt", a.data, "--split",
                     a.split, "--output", methods / variant, "--warmup", "3", "--repeats", "10"])
        run([sys.executable, REPO / "tools" / "evaluate.py", "--data", a.data, "--split", a.split, "--methods-root",
             methods, "--out", out])

    summary = {r["method"]: r for r in csv.DictReader((out / "summary.csv").open(encoding="utf-8"))
               if r.get("scene") == "all"}
    lines = ["# A1-A4 ablations (FR-14)", "",
             f"Each variant trained {yaml.safe_load((REPO / 'configs/ablations' / f'{BASELINE}.yaml').read_text())['epochs']}"
             " epochs on dataset v1 lean (`configs/ablations/`), scored on the validation split (`checker`, 60 frames, "
             "seed 0) by `tools/evaluate.py` on the remodulated output. `python tools/run_ablations.py` reproduces it.", "",
             "| Ablation | Variant | Change | Parameters | PSNR gamma (dB) | SSIM gamma | RMSE linear | Denoise ms (512x512) |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    base_psnr = None
    rows = []
    for variant, (ablation, change) in VARIANTS.items():
        s = summary.get(variant)
        run_dir = REPO / yaml.safe_load((REPO / "configs/ablations" / f"{variant}.yaml").read_text())["output_dir"]
        ts = run_dir / "training_summary.json"
        params = json.loads(ts.read_text())["parameters"] if ts.is_file() else ""
        if s is None:
            lines.append(f"| {ablation} | {variant} | {change} | {params} | not run | | | |")
            continue
        psnr = float(s["psnr_gamma_mean"])
        if variant == BASELINE:
            base_psnr = psnr
        rows.append((ablation, variant, change, params, psnr, float(s["ssim_gamma_mean"]), float(s["rmse_linear_mean"]),
                     float(s["denoise_ms_mean"]) if s.get("denoise_ms_mean") else float("nan")))
    for ablation, variant, change, params, psnr, ssim, rmse, ms in rows:
        delta = f" ({psnr - base_psnr:+.2f})" if base_psnr is not None and variant != BASELINE else ""
        lines.append(f"| {ablation} | {variant} | {change} | {params:,} | {psnr:.2f}{delta} | {ssim:.4f} | {rmse:.4f} | {ms:.2f} |")
    noisy = summary.get("noisy")
    if noisy:
        lines.append(f"| - | noisy 1 spp | input | | {float(noisy['psnr_gamma_mean']):.2f} | "
                     f"{float(noisy['ssim_gamma_mean']):.4f} | {float(noisy['rmse_linear_mean']):.4f} | |")
    lines += ["", f"`{'`, `'.join(SAME_AS_BASELINE)}` are the baseline configuration and share its row.", "",
              "Per-frame rows, charts and the environment block: `results/ablations/evaluation.csv`, `summary.csv`, "
              "`*.svg`. Development laptop (RTX 4060 Laptop GPU); not the PDD target GPU."]
    readme = out / "README.md"
    # The hand-written discussion below NOTES_HEADING survives a regenerated table.
    notes = readme.read_text(encoding="utf-8").partition(NOTES_HEADING) if readme.is_file() else ("", "", "")
    text = "\n".join(lines) + "\n" + (f"\n{NOTES_HEADING}{notes[2]}" if notes[1] else "")
    readme.write_text(text, encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
