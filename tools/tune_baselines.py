#!/usr/bin/env python3
"""Tune the classical baselines on the validation scene only (issue #19).

    python tools/tune_baselines.py --data DATA --scene checker [--method all] [--rounds 2]

DATA holds frames of the validation scene (render them with tools/make_dataset.py or lumen_dataset; see
docs/BASELINES.md). The tuner refuses frames of any other scene, in particular the test scenes. For each method
it runs coordinate descent over the parameters (each tries x0.25, x0.5, x1, x2, x4 of its current value) and keeps
the setting with the best mean gamma-space PSNR against the reference (higher is better; sigma_normal and
sigma_depth are capped by BOUNDS so the geometry guides stay active), then writes
tools/baseline_params.json and results/baselines/tuning.csv (one row per evaluation, with the commit hash and
environment block). NumPy only.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baselines  # noqa: E402
import capture_env  # noqa: E402
import lumen_data  # noqa: E402
import lumen_exr  # noqa: E402
import lumen_metrics  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
FIXED = {"radius", "iterations"}  # structural, not tuned
# Upper bounds that keep the geometry guides doing their job: on a texture-dominated validation scene the
# unconstrained search loosens them until the "guided" filters are just blurs (seen at sigma_normal 2.4).
BOUNDS = {"sigma_normal": 0.6, "sigma_depth": 0.1}
TEST_SCENES = {"gallery", "held_out"}


def load_images(data: Path, scene: str, max_seeds: int) -> list[tuple[np.ndarray, dict, np.ndarray]]:
    frames = lumen_data.list_frames(data, None, None, None)
    other = sorted({s for s, _, _ in frames if s != scene})
    if other:
        raise SystemExit(f"{data} holds frames of {other}; tuning uses the validation scene '{scene}' only")
    if scene in TEST_SCENES:
        raise SystemExit(f"'{scene}' is a test scene; tune on the validation scene")
    items = []
    for _, _, fdir in frames:
        g = lumen_data.read_guides(fdir)
        ref = lumen_exr.read_rgb(fdir / "ref.exr").astype(np.float32)
        for k in lumen_data.noisy_seeds(fdir)[:max_seeds]:
            items.append((lumen_exr.read_rgb(fdir / f"beauty_s{k}.exr").astype(np.float32), g, ref))
    return items


def score(method: str, params: dict, items) -> tuple[float, float]:
    """(mean gamma PSNR, mean linear RMSE) of the method over all images."""
    ps, rs = [], []
    for noisy, g, ref in items:
        out = baselines.denoise(method, noisy, g, params)
        m = lumen_metrics.image_metrics(out, ref)
        ps.append(m["psnr_gamma"])
        rs.append(m["rmse_linear"])
    return float(np.mean(ps)), float(np.mean(rs))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--scene", default="checker", help="the validation scene")
    ap.add_argument("--method", nargs="+", default=["all"], choices=["all"] + baselines.METHODS)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-seeds", type=int, default=1, help="noisy seeds per frame used for tuning")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "baselines")
    args = ap.parse_args()

    items = load_images(args.data, args.scene, args.max_seeds)
    noisy_psnr = float(np.mean([lumen_metrics.image_metrics(n, r)["psnr_gamma"] for n, _, r in items]))
    methods = baselines.METHODS if "all" in args.method else args.method
    env = capture_env.capture()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    params = baselines.load_params()
    log: list[dict] = []
    summary: dict[str, dict] = {}
    print(f"{len(items)} images of '{args.scene}'; noisy input: {noisy_psnr:.2f} dB (gamma PSNR)")
    for m in methods:
        cur = dict(params[m])
        best, rmse = score(m, cur, items)
        start = (best, dict(cur))
        log.append({"method": m, "round": 0, "param": "(start)", "value": "", "psnr_gamma": best, "rmse_linear": rmse})
        for rnd in range(1, args.rounds + 1):
            for name in [k for k in cur if k not in FIXED]:
                base = cur[name]
                for f in (0.25, 0.5, 2.0, 4.0):
                    trial = dict(cur)
                    trial[name] = min(base * f, BOUNDS.get(name, float("inf")))
                    if trial[name] == base:
                        continue
                    p, r = score(m, trial, items)
                    log.append({"method": m, "round": rnd, "param": name, "value": trial[name], "psnr_gamma": p, "rmse_linear": r})
                    if p > best + 1e-6:
                        best, cur = p, trial
                print(f"  {m} round {rnd} {name}: {cur[name]:.4g}  ({best:.3f} dB)", flush=True)
        params[m] = cur
        summary[m] = {"start_psnr_gamma": start[0], "tuned_psnr_gamma": best, "start_params": start[1], "params": cur}
        print(f"{m}: {start[0]:.3f} -> {best:.3f} dB with {cur}")

    out = baselines.PARAMS_JSON
    prev = json.loads(out.read_text()) if out.is_file() else {"params": {}}
    prev["params"].update({m: summary[m]["params"] for m in summary})
    prev["tuned_on"] = {"scene": args.scene, "images": len(items), "noisy_input_psnr_gamma": noisy_psnr, "date": stamp,
                        "commit": env["commit"], "objective": "mean gamma PSNR vs reference",
                        "per_method": {m: {k: summary[m][k] for k in ("start_psnr_gamma", "tuned_psnr_gamma")} for m in summary}}
    out.write_text(json.dumps(prev, indent=2) + "\n")
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / f"tuning_{stamp}_{env['commit'][:8]}.csv"
    fields = ["date", "method", "round", "param", "value", "psnr_gamma", "rmse_linear", "scene", "images",
              "commit", "dirty", "cpu", "logical_cores", "os"]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in log:
            w.writerow({"date": stamp, **r, "scene": args.scene, "images": len(items), "commit": env["commit"],
                        "dirty": env["dirty"], "cpu": env.get("cpu"), "logical_cores": env.get("logical_cores"), "os": env.get("os")})
    (args.out / "tuning_latest.csv").write_text(csv_path.read_text())
    print(f"wrote {out} and {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
