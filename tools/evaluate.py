#!/usr/bin/env python3
"""Evaluation harness (FR-11, issue #25): score every method on a split, write CSV and charts.

    python tools/evaluate.py --data data/v1 --split test --methods-root results/denoised --out results/eval/v1
    python tools/evaluate.py --data DATA --methods unet=results/unet oidn=results/oidn --out OUT

Methods are directories laid out as `<root>/<scene>/<frame:04d>/denoised_s<k>.exr`: every sub-directory of
`--methods-root` is one method (the classical baselines of tools/baselines.py, the U-Net, OIDN, ...), and
`--methods name=path` adds single directories. The unprocessed noisy renders (`beauty_s<k>.exr`) are always
scored as the method `noisy` (`--no-noisy` drops it). Every image is compared with the frame's `ref.exr`.

Outputs in --out:
  evaluation.csv   one row per (method, scene, frame, seed): rmse/psnr/ssim on linear and on gamma images, the
                   runtime columns, a status (ok, missing, shape_mismatch), and the commit hash and environment
                   block (NFR-6)
  summary.csv      per method (all scenes) and per method and scene: mean, min and max over frames (seeds averaged
                   within a frame first), plus runtimes and the number of frames scored and missing
  summary.md       the same as a table, plus the charts
  psnr_gamma.svg, ssim_gamma.svg, rmse_linear.svg, runtime.svg

Runtime columns: `render_ms_per_noisy` is derived from frame.json as (render_ms - reference_ms) / seeds, i.e. one
noisy render including its share of the AOV pass, measured on the dataset machine; `denoise_ms` is the method's
`timing.json` median per image (device-synchronized for GPU methods, as that file's `synchronized` flag says) or
empty when the method has none; `end_to_end_ms` is their sum when both exist. NumPy only.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_env  # noqa: E402
import lumen_data  # noqa: E402
import lumen_exr  # noqa: E402
import lumen_metrics  # noqa: E402

METRICS = ["rmse_linear", "psnr_linear", "ssim_linear", "rmse_gamma", "psnr_gamma", "ssim_gamma"]
ENV_FIELDS = ["commit", "dirty", "gpu", "driver", "cuda_toolkit", "cpu", "logical_cores", "os"]
COLORS = ["#6b7280", "#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#be185d"]


def discover_methods(root: Path | None, extra: list[str]) -> dict[str, Path]:
    methods: dict[str, Path] = {}
    if root:
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            if any(d.glob("*/*/denoised_s*.exr")):
                methods[d.name] = d
    for spec in extra:
        name, _, path = spec.partition("=")
        if not path:
            name, path = Path(spec).name, spec
        methods[name] = Path(path)
    return methods


def _num(x):
    return None if x is None else float(x)


def evaluate(data: Path, methods: dict[str, Path], split: str | None, scenes: list[str] | None,
             frame_range: tuple[int, int] | None, seeds: list[int] | None, include_noisy: bool) -> list[dict]:
    env = capture_env.capture()
    env_cols = {k: env.get(k) for k in ENV_FIELDS}
    rows: list[dict] = []
    frames = lumen_data.list_frames(data, split, scenes, frame_range)
    if not frames:
        raise SystemExit(f"no frames found in {data} (split {split}, scenes {scenes}, frames {frame_range})")
    names = (["noisy"] if include_noisy else []) + list(methods)
    for scene, frame, fdir in frames:
        ref = lumen_exr.read_rgb(fdir / "ref.exr").astype(np.float32)
        fj = lumen_data.read_json(fdir / "frame.json") or {}
        use = seeds if seeds is not None else lumen_data.noisy_seeds(fdir)
        n_seeds = max(1, len(lumen_data.noisy_seeds(fdir)))
        render_ms = None
        if fj.get("render_ms") is not None and fj.get("reference_ms") is not None:
            render_ms = (float(fj["render_ms"]) - float(fj["reference_ms"])) / n_seeds
        for name in names:
            mdir = None if name == "noisy" else methods[name]
            timing = lumen_data.read_json(mdir / scene / frame / "timing.json") if mdir else None
            for k in use:
                base = {"method": name, "split": split or "", "scene": scene, "frame": frame, "seed": k}
                path = fdir / f"beauty_s{k}.exr" if mdir is None else mdir / scene / frame / f"denoised_s{k}.exr"
                if not path.is_file():
                    rows.append({**base, "status": "missing", "path": str(path), **env_cols})
                    continue
                img = lumen_exr.read_rgb(path).astype(np.float32)
                if img.shape != ref.shape:
                    rows.append({**base, "status": "shape_mismatch", "path": str(path), **env_cols})
                    continue
                denoise_ms = 0.0 if mdir is None else _num((timing or {}).get("median_ms"))
                e2e = None if (render_ms is None or denoise_ms is None) else render_ms + denoise_ms
                rows.append({**base, "status": "ok", **lumen_metrics.image_metrics(img, ref),
                             "render_ms_per_noisy": render_ms, "denoise_ms": denoise_ms, "end_to_end_ms": e2e,
                             "device": (timing or {}).get("device", "none" if mdir is None else None),
                             "synchronized": (timing or {}).get("synchronized"), "path": str(path), **env_cols})
    return rows


def _stats(values: list[float]) -> tuple[float, float, float]:
    return float(np.mean(values)), float(np.min(values)), float(np.max(values))


def summarize(rows: list[dict]) -> list[dict]:
    """Per method (scene 'all') and per method and scene: mean/min/max over frames; seeds averaged within a frame."""
    ok = [r for r in rows if r["status"] == "ok"]
    bad = [r for r in rows if r["status"] != "ok"]
    out = []
    methods = list(dict.fromkeys(r["method"] for r in rows))
    scenes = list(dict.fromkeys(r["scene"] for r in rows))
    for m in methods:
        for scene in ["all"] + scenes:
            sel = [r for r in ok if r["method"] == m and (scene == "all" or r["scene"] == scene)]
            miss = [r for r in bad if r["method"] == m and (scene == "all" or r["scene"] == scene)]
            if not sel and not miss:
                continue
            per_frame: dict[tuple, list[dict]] = defaultdict(list)
            for r in sel:
                per_frame[(r["scene"], r["frame"])].append(r)
            row = {"method": m, "scene": scene, "frames": len(per_frame), "images": len(sel),
                   "missing_images": len(miss), "split": (sel or miss)[0]["split"]}
            for key in METRICS:
                if per_frame:
                    mean, lo, hi = _stats([float(np.mean([r[key] for r in v])) for v in per_frame.values()])
                    row.update({f"{key}_mean": mean, f"{key}_min": lo, f"{key}_max": hi})
            for key in ("render_ms_per_noisy", "denoise_ms", "end_to_end_ms"):
                vals = [float(r[key]) for r in sel if r.get(key) is not None]
                if vals:
                    row[f"{key}_mean"] = float(np.mean(vals))
            out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def bar_chart(path: Path, title: str, ylabel: str, items: list[tuple[str, float, float | None, float | None]],
              log: bool = False) -> None:
    """items: (label, mean, min, max); min/max draw a whisker. Dependency-free SVG."""
    W, H, L, R, T, B = 720, 420, 80, 30, 46, 110
    vals = [v for _, m, lo, hi in items for v in (m, lo, hi) if v is not None and math.isfinite(v) and (v > 0 or not log)]
    if not vals:
        return
    if log:
        y0, y1 = math.floor(math.log10(min(vals))), math.ceil(math.log10(max(vals)))
        y1 = max(y1, y0 + 1)
        def Y(v):
            return H - B - (math.log10(max(v, 10 ** y0)) - y0) / (y1 - y0) * (H - T - B)
        ticks = [(10 ** e, f"1e{e}") for e in range(y0, y1 + 1)]
    else:
        lo_v, hi_v = min(0.0, min(vals)), max(vals)
        step = 10 ** math.floor(math.log10(max(hi_v - lo_v, 1e-9)))
        y0, y1 = math.floor(lo_v / step) * step, math.ceil(hi_v / step) * step
        if y1 == y0:
            y1 = y0 + step
        def Y(v):
            return H - B - (v - y0) / (y1 - y0) * (H - T - B)
        n = int(round((y1 - y0) / step))
        ticks = [(y0 + i * step, f"{y0 + i * step:.4g}") for i in range(n + 1)]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{W / 2}" y="24" text-anchor="middle" font-size="15">{title}</text>']
    for v, lab in ticks:
        out.append(f'<line x1="{L}" y1="{Y(v):.1f}" x2="{W - R}" y2="{Y(v):.1f}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{lab}</text>')
    out.append(f'<text transform="translate(20,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    slot = (W - L - R) / len(items)
    bw = min(60.0, slot * 0.6)
    for i, (label, mean, lo, hi) in enumerate(items):
        cx = L + slot * (i + 0.5)
        c = COLORS[i % len(COLORS)]
        if mean is not None and math.isfinite(mean):
            base = Y(10 ** y0) if log else Y(max(y0, 0.0))
            top = Y(mean)
            out.append(f'<rect x="{cx - bw / 2:.1f}" y="{min(top, base):.1f}" width="{bw:.1f}" height="{abs(base - top):.1f}" fill="{c}"/>')
            out.append(f'<text x="{cx:.1f}" y="{min(top, base) - 5:.1f}" text-anchor="middle">{mean:.3g}</text>')
        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
            out.append(f'<line x1="{cx:.1f}" y1="{Y(lo):.1f}" x2="{cx:.1f}" y2="{Y(hi):.1f}" stroke="#111" stroke-width="1.5"/>')
            for v in (lo, hi):
                out.append(f'<line x1="{cx - 6:.1f}" y1="{Y(v):.1f}" x2="{cx + 6:.1f}" y2="{Y(v):.1f}" stroke="#111" stroke-width="1.5"/>')
        out.append(f'<text transform="translate({cx:.1f},{H - B + 14}) rotate(40)" text-anchor="start">{label}</text>')
    out.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="#111"/>')
    out.append("</svg>")
    path.write_text("\n".join(out))


def charts(out: Path, summary: list[dict]) -> list[str]:
    allrows = [r for r in summary if r["scene"] == "all" and r["frames"] > 0]
    made = []
    for key, title, ylabel in (("psnr_gamma", "PSNR on gamma-encoded images (higher is better)", "dB"),
                               ("ssim_gamma", "SSIM on gamma-encoded images (higher is better)", "SSIM"),
                               ("rmse_linear", "RMSE on linear radiance (lower is better)", "RMSE")):
        items = [(r["method"], r[f"{key}_mean"], r[f"{key}_min"], r[f"{key}_max"]) for r in allrows]
        bar_chart(out / f"{key}.svg", title + " - mean, min-max over frames", ylabel, items)
        made.append(f"{key}.svg")
    rt = [(r["method"], r["denoise_ms_mean"], None, None) for r in allrows if r.get("denoise_ms_mean")]
    if rt:
        bar_chart(out / "runtime.svg", "Denoise time per image (log scale, median of the method's timing runs)", "ms", rt, log=True)
        made.append("runtime.svg")
    return made


def fmt(v, d=3):
    return "" if v is None else f"{v:.{d}f}"


def write_markdown(path: Path, summary: list[dict], env: dict, args, made: list[str]) -> None:
    lines = ["# Evaluation", "",
             f"Data `{args.data}`, split `{args.split or 'all frames'}`, commit `{env['commit'][:12]}`"
             + (" (dirty tree)" if env.get("dirty") else "") + f", CPU {env.get('cpu')}, GPU {env.get('gpu') or 'none'}.", "",
             "Mean, min and max are over frames (noisy seeds averaged within a frame). PSNR/SSIM peak 1.0; gamma = clamp to [0, 1] then "
             "encode with gamma 2.2; linear = unclamped radiance.", "",
             "| Method | Frames | Missing | PSNR gamma (mean, min-max) | SSIM gamma (mean) | RMSE linear (mean) | Denoise ms | End-to-end ms |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in (x for x in summary if x["scene"] == "all"):
        if r["frames"] == 0:
            lines.append(f"| {r['method']} | 0 | {r['missing_images']} | no frames scored | | | | |")
            continue
        lines.append(f"| {r['method']} | {r['frames']} | {r['missing_images']} | {r['psnr_gamma_mean']:.2f} ({r['psnr_gamma_min']:.2f}-{r['psnr_gamma_max']:.2f}) "
                     f"| {r['ssim_gamma_mean']:.3f} | {r['rmse_linear_mean']:.4f} | {fmt(r.get('denoise_ms_mean'), 1)} | {fmt(r.get('end_to_end_ms_mean'), 1)} |")
    lines += ["", "Per-scene rows are in `summary.csv`; per-image rows in `evaluation.csv`.", ""]
    lines += [f"![{m}]({m})" for m in made]
    lines += ["", "Runtime notes: `denoise_ms` is each method's `timing.json` median (empty when the method wrote none); "
              "`end-to-end` adds one noisy render's time from `frame.json`. See `tools/evaluate.py` for the exact definitions.", ""]
    path.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default=None, help="split name from the dataset's manifest.json (default: every frame)")
    ap.add_argument("--methods-root", type=Path, default=None, help="directory whose sub-directories are methods")
    ap.add_argument("--methods", nargs="*", default=[], help="extra methods as name=path")
    ap.add_argument("--scenes", nargs="*")
    ap.add_argument("--frames", default=None, help="A:B frame range, end exclusive")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--no-noisy", action="store_true")
    args = ap.parse_args()
    methods = discover_methods(args.methods_root, args.methods)
    fr = tuple(int(x) for x in args.frames.split(":")) if args.frames else None
    rows = evaluate(args.data, methods, args.split, args.scenes, fr, args.seeds, not args.no_noisy)
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "evaluation.csv", rows)
    write_csv(args.out / "summary.csv", summary)
    made = charts(args.out, summary)
    env = capture_env.capture()
    write_markdown(args.out / "summary.md", summary, env, args, made)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"{len(rows)} rows ({ok} ok, {len(rows) - ok} missing or mismatched); methods: {', '.join(dict.fromkeys(r['method'] for r in rows))}")
    for r in (x for x in summary if x["scene"] == "all" and x["frames"]):
        print(f"  {r['method']:<12} PSNR(gamma) {r['psnr_gamma_mean']:.2f} dB  SSIM(gamma) {r['ssim_gamma_mean']:.3f}  frames {r['frames']}")
    print(f"wrote {args.out}/evaluation.csv, summary.csv, summary.md, {', '.join(made)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
