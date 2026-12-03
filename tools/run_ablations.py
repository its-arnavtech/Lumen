#!/usr/bin/env python3
"""A1-A4 ablations (FR-14, issue #36): train each variant with one or more training seeds, then score
every checkpoint on the validation and test splits with the evaluation harness (remodulated gamma
PSNR / SSIM, linear RMSE, synchronized denoise time).

    python tools/run_ablations.py                               # seed 0, val + test
    python tools/run_ablations.py --seeds 0 1                   # adds a second training seed
    python tools/run_ablations.py --seeds 0 1 --report-only     # rebuild results/ablations/README.md

Seed 0 trains into the `output_dir` of `configs/ablations/<variant>.yaml`; seed N trains a copy of
that config (written to `outputs/ablations/configs/`) into `<output_dir>_seed<N>`. Denoised frames go
to `outputs/ablations_methods/<split>_seed<N>/<variant>`, evaluations to
`results/ablations/<split>_seed<N>/`. Only noisy seed 0 of each frame is denoised and scored.

`best.pt` is picked by validation PSNR, so the validation scores flatter every variant; the test
split (scenes no variant trained or was selected on) is the one the comparison rests on.

The training log's "best val PSNR" is not used: it is measured on demodulated targets, so it is not
comparable between demodulation on and off (A2). Four of the ten configs in configs/ablations/ are the
same network (the baseline: colour + normal + depth, demodulated, gradient loss, width 32); it is
trained once per seed and reported for each of them.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
METHODS = REPO / "outputs" / "ablations_methods"
RESULTS = REPO / "results" / "ablations"


def run(cmd: list) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    if subprocess.run([str(c) for c in cmd], cwd=REPO).returncode != 0:
        raise SystemExit(f"failed: {cmd}")


def base_config(variant: str) -> dict:
    return yaml.safe_load((REPO / "configs" / "ablations" / f"{variant}.yaml").read_text(encoding="utf-8"))


def run_dir(variant: str, seed: int) -> Path:
    base = REPO / base_config(variant)["output_dir"]
    return base if seed == 0 else base.with_name(f"{base.name}_seed{seed}")


def config_path(variant: str, seed: int) -> Path:
    """The training config for one variant and training seed (seed 0 is the checked-in file)."""
    if seed == 0:
        return REPO / "configs" / "ablations" / f"{variant}.yaml"
    cfg = base_config(variant)
    cfg["seed"] = seed
    cfg["output_dir"] = run_dir(variant, seed).relative_to(REPO).as_posix()
    path = REPO / "outputs" / "ablations" / "configs" / f"{variant}_seed{seed}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def label(split: str, seed: int) -> str:
    return f"{split}_seed{seed}"


def train_and_infer(variants: list[str], seeds: list[int], splits: list[str], data: Path) -> None:
    for seed in seeds:
        for variant in variants:
            rdir = run_dir(variant, seed)
            if not (rdir / "training_summary.json").is_file():
                cmd = [sys.executable, "-m", "lumen.train", config_path(variant, seed)]
                if (rdir / "checkpoints" / "last.pt").is_file():
                    cmd += ["--resume", rdir / "checkpoints" / "last.pt"]
                run(cmd)
            for split in splits:
                out = METHODS / label(split, seed) / variant
                if not out.is_dir():
                    run([sys.executable, "-m", "lumen.infer", rdir / "checkpoints" / "best.pt", data, "--split", split,
                         "--seed", "0", "--output", out, "--warmup", "3", "--repeats", "10"])


def evaluate(seeds: list[int], splits: list[str], data: Path) -> None:
    for seed in seeds:
        for split in splits:
            run([sys.executable, REPO / "tools" / "evaluate.py", "--data", data, "--split", split, "--seeds", "0",
                 "--methods-root", METHODS / label(split, seed), "--out", RESULTS / label(split, seed)])


def load_scores() -> dict[tuple[str, int], dict[str, dict]]:
    """(split, seed) -> method -> the scene-'all' row of that evaluation's summary.csv."""
    scores = {}
    for summary in sorted(RESULTS.glob("*_seed*/summary.csv")):
        split, _, seed = summary.parent.name.rpartition("_seed")
        with summary.open(encoding="utf-8") as stream:
            scores[(split, int(seed))] = {r["method"]: r for r in csv.DictReader(stream) if r.get("scene") == "all"}
    return scores


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _db(value: float) -> str:
    return f"{value:.1f} dB" if math.isfinite(value) else "NaN"


def divergences(variant: str, seed: int, drop_db: float = 3.0) -> tuple[list[str], int]:
    """Times the run's validation PSNR fell more than drop_db below its best so far, with the epoch at
    which it got back to that best; and the run's AMP-skipped step count."""
    log = run_dir(variant, seed) / "validation_log.csv"
    if not log.is_file():
        return [], 0
    with log.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    skipped = sum(int(r.get("skipped_steps") or 0) for r in rows)
    best, best_epoch, dropped_at, low = float("-inf"), None, None, None
    events = []
    for r in rows:
        epoch, psnr = int(r["epoch"]), float(r["val_psnr"])
        psnr = psnr if math.isfinite(psnr) else float("-inf")  # NaN weights or outputs
        if dropped_at is None and psnr < best - drop_db:
            dropped_at, low, before = epoch, psnr, best
        elif dropped_at is not None:
            low = min(low, psnr)
            if psnr >= before:
                events.append(f"fell from {before:.1f} to {_db(low)} at epoch {dropped_at}, back by epoch {epoch}")
                dropped_at = None
        if psnr > best:
            best, best_epoch = psnr, epoch
    if dropped_at is not None:
        events.append(f"fell from {before:.1f} to {_db(low)} at epoch {dropped_at} and never came back, "
                      f"so `best.pt` is epoch {best_epoch}")
    return events, skipped


def training_incidents(seeds: list[int]) -> list[str]:
    notes = []
    for seed in seeds:
        for variant in VARIANTS:
            events, skipped = divergences(variant, seed)
            if events:  # a few skipped steps are normal: the AMP scaler calibrates its scale at the start
                notes.append(f"* `{variant}` seed {seed}: validation PSNR {'; '.join(events)} "
                             f"({skipped} AMP-skipped steps in the run).")
    return notes


def report() -> str:
    scores = load_scores()
    seeds = sorted({seed for _, seed in scores})
    splits = [s for s in ("test", "val") if any(split == s for split, _ in scores)]
    if not splits:
        raise SystemExit(f"no evaluations under {RESULTS}")
    main = splits[0]

    def metric(split: str, variant: str, key: str) -> list[float]:
        return [float(scores[(split, s)][variant][key]) for s in seeds
                if (split, s) in scores and variant in scores[(split, s)]]

    def per_seed(split: str, variant: str) -> str:
        values = [f"{float(scores[(split, s)][variant]['psnr_gamma_mean']):.2f}"
                  + (" †" if divergences(variant, s)[0] else "")
                  for s in seeds if variant in scores.get((split, s), {})]
        return " / ".join(values) if values else "not run"

    def consistency(variant: str) -> str:
        """How many (split, seed) pairs move the same way as the mean test difference."""
        diffs = []
        for (split, seed), rows in sorted(scores.items()):
            if variant in rows and BASELINE in rows:
                diffs.append(float(rows[variant]["psnr_gamma_mean"]) - float(rows[BASELINE]["psnr_gamma_mean"]))
        better = sum(d > 0 for d in diffs)
        return f"{better}/{len(diffs)} better" if diffs else ""

    base = {split: mean(metric(split, BASELINE, "psnr_gamma_mean")) for split in splits}
    epochs = base_config(BASELINE)["epochs"]
    lines = [
        "# A1-A4 ablations (FR-14)", "",
        f"Each variant trained {epochs} epochs on dataset v1 lean (`configs/ablations/`) with training seeds "
        f"{', '.join(map(str, seeds))}, then scored by `tools/evaluate.py` on the remodulated output of noisy seed 0. "
        "`test` is `gallery` + `held_out` (60 frames, never trained or selected on); `val` is `checker` (60 frames, "
        "also used to pick `best.pt`). `python tools/run_ablations.py --seeds "
        f"{' '.join(map(str, seeds))}` reproduces it.", "",
        "PSNR columns list one value per training seed, then the mean over seeds and its difference from the "
        "baseline. \"Consistent\" counts the (split, training seed) pairs in which the variant beat the baseline "
        "trained with the same seed. † marks a run whose training diverged (see the incidents below the table); "
        "means and comparisons that include one measure the divergence as much as the variant.", "",
        f"| Ablation | Variant | Change | Parameters | {main} PSNR per seed | {main} PSNR mean | {main} SSIM | "
        f"{main} RMSE linear | " + " | ".join(f"{s} PSNR mean" for s in splits[1:]) +
        (" | " if splits[1:] else "") + "Consistent | Denoise ms |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | " + "---: | " * len(splits[1:]) + "---: | ---: |",
    ]
    for variant, (ablation, change) in VARIANTS.items():
        ts = run_dir(variant, 0) / "training_summary.json"
        params = f"{json.loads(ts.read_text())['parameters']:,}" if ts.is_file() else ""
        cells = [ablation, variant, change, params, per_seed(main, variant)]
        for i, split in enumerate(splits):
            psnr = mean(metric(split, variant, "psnr_gamma_mean"))
            delta = "" if variant == BASELINE else f" ({psnr - base[split]:+.2f})"
            cells.append(f"{psnr:.2f}{delta}")
            if i == 0:
                cells.append(f"{mean(metric(split, variant, 'ssim_gamma_mean')):.4f}")
                cells.append(f"{mean(metric(split, variant, 'rmse_linear_mean')):.4f}")
        cells.append("" if variant == BASELINE else consistency(variant))
        # Fastest run: every inference pass times the same network, and other load on the laptop only slows one down.
        ms = [float(rows[variant]["denoise_ms_mean"]) for rows in scores.values()
              if variant in rows and rows[variant].get("denoise_ms_mean")]
        cells.append(f"{min(ms):.2f}" if ms else "")
        lines.append("| " + " | ".join(cells) + " |")
    noisy = [scores[(main, s)]["noisy"] for s in seeds if "noisy" in scores.get((main, s), {})]
    if noisy:
        n = noisy[0]
        lines.append(f"| - | noisy 1 spp | input | | | {float(n['psnr_gamma_mean']):.2f} | "
                     f"{float(n['ssim_gamma_mean']):.4f} | {float(n['rmse_linear_mean']):.4f} | "
                     + " | ".join(f"{float(scores[(s, seeds[0])]['noisy']['psnr_gamma_mean']):.2f}" for s in splits[1:])
                     + (" | " if splits[1:] else "") + " | |")
    lines += [
        "", f"`{'`, `'.join(SAME_AS_BASELINE)}` are the baseline configuration and share its row. Denoise ms is the "
        "synchronized PyTorch fp16 time at 512x512 (per-frame medians, averaged over the split), from the fastest of "
        "the variant's inference passes; the others ran while the laptop had other load.", "",
        "Per-frame rows, per-scene summaries and charts: `results/ablations/<split>_seed<N>/`. Development laptop "
        "(RTX 4060 Laptop GPU); not the PDD target GPU.",
    ]
    clip = float(base_config(BASELINE).get("grad_clip_norm") or 0.0)
    if clip > 0:
        lines += ["", f"Training clips the gradient norm at {clip:g} (`grad_clip_norm`, DECISIONS.md D13). "
                  + clipping_summary(seeds)]
    incidents = training_incidents(seeds)
    lines += [""] + (["Training incidents (from each run's `validation_log.csv`; `best.pt` is the best epoch, so a "
                      "run that recovered is still scored):", "", *incidents] if incidents else
                     ["No run diverged: no run's validation PSNR fell more than 3 dB below its best so far."])
    return "\n".join(lines) + "\n"


def clipping_summary(seeds: list[int]) -> str:
    """How often the clip engaged, from the clipped_fraction column of every run's validation log."""
    fractions, peaks = [], []
    for seed in seeds:
        for variant in VARIANTS:
            log = run_dir(variant, seed) / "validation_log.csv"
            if not log.is_file():
                continue
            with log.open(encoding="utf-8") as stream:
                values = [float(r["clipped_fraction"]) for r in csv.DictReader(stream) if r.get("clipped_fraction")]
            if values:
                fractions.append(mean(values))
                peaks.append((max(values), variant, seed))
    if not fractions:
        return ""
    peak, variant, seed = max(peaks)
    return (f"Across the {len(fractions)} runs, a mean {100 * mean(fractions):.2f}% of steps were clipped; the most "
            f"in any one epoch was {100 * peak:.1f}% (`{variant}` seed {seed}).")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "data/v1_lean", help="EXR dataset (for inference)")
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="training seeds")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a = ap.parse_args(argv)

    if not a.report_only:
        train_and_infer(a.variants, a.seeds, a.splits, a.data)
        evaluate(a.seeds, a.splits, a.data)

    readme = RESULTS / "README.md"
    # The hand-written discussion below NOTES_HEADING survives a regenerated table.
    notes = readme.read_text(encoding="utf-8").partition(NOTES_HEADING) if readme.is_file() else ("", "", "")
    text = report() + (f"\n{NOTES_HEADING}{notes[2]}" if notes[1] else "")
    readme.parent.mkdir(parents=True, exist_ok=True)
    readme.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
