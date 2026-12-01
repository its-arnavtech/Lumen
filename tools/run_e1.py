#!/usr/bin/env python3
"""PoC E1: white-furnace and RMSE-vs-spp correctness experiment (hypothesis H1, issue #11).

    python tools/run_e1.py                       # PoC sizes, CPU back end (a minute or two)
    python tools/run_e1.py --backend gpu         # same experiment on the GPU back end
    python tools/run_e1.py --quick               # small smoke run, not PoC numbers

Part A (furnace): render S0 (diffuse sphere, albedo 1, uniform environment of radiance 1)
at 1024 spp. The mean pixel value must be within 1% of 1.0.

Part B (convergence): render S1 at 128x128 with 1, 4, 16, 64 and 256 spp, --repeats
independent seeds each, against a 4096-spp reference rendered with its own seed. RMSE is taken
on linear radiance over all pixels and channels (no clamp, no tone map). A least-squares line
through log10(RMSE) against log10(spp) must have a slope in [-0.6, -0.4] (ideal Monte Carlo:
-0.5).

H1 passes when both hold. Supplementary, not part of the criterion: a second independent
4096-spp render gives the reference's own noise (MSE(refA, refB) / 2), and the table also
reports the RMSE with that term subtracted, so the effect of an imperfect reference on the
slope is visible.

Output goes to results/e1/: furnace_<ts>_<sha>.csv and rmse_<ts>_<sha>.csv (plus
*_latest.csv), each row carrying the commit hash and environment block (NFR-6), the
RMSE-vs-spp plot rmse_vs_spp.svg, a PNG ladder of the S1 renders, and summary.md (the results
log entry). Run it on a clean tree at the commit you want logged. Beauty images are stored as
half-float EXR by lumen_render; that quantization (relative 2^-11) is far below the
quantities measured here and is noted in summary.md.

NumPy and the standard library only.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_env  # noqa: E402
import lumen_exr  # noqa: E402
from render_demo import tonemap, write_png  # noqa: E402
from run_poc import ENV_FIELDS, rel, svg_loglog  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SPP_LEVELS = [1, 4, 16, 64, 256]
FURNACE_TOL = 0.01
SLOPE_LO, SLOPE_HI = -0.6, -0.4
REF_SEEDS = (9001, 9002)


def find_render(bin_dir: Path) -> Path:
    for cand in (bin_dir / "lumen_render.exe", bin_dir / "lumen_render"):
        if cand.exists():
            return cand
    raise SystemExit(f"lumen_render not found in {bin_dir}; build first (cmake --build build)")


def render(exe: Path, scene: str, backend: str, res: int, spp: int, seed: int, out_dir: Path) -> dict:
    cmd = [str(exe), "--scene", scene, "--backend", backend, "--res", f"{res}x{res}", "--spp", str(spp),
           "--seed", str(seed), "--out-dir", str(out_dir), "--json"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def read_beauty(d: Path) -> np.ndarray:
    return lumen_exr.read_rgb(d / "beauty.exr").astype(np.float64)


def furnace(exe: Path, backend: str, res: int, spp: int, tmp: Path) -> dict:
    d = tmp / "furnace"
    stats = render(exe, "s0_furnace", backend, res, spp, 1, d)
    img = read_beauty(d)
    depth = lumen_exr.read_channel(d / "depth.exr")  # 0 where the primary ray escaped
    on_sphere = depth > 0
    sphere = img[on_sphere]
    mean_all = float(img.mean())
    return {
        "scene": "s0_furnace", "width": res, "height": res, "spp": spp, "seed": 1, "backend": backend,
        "mean_all": mean_all,
        "mean_r": float(img[..., 0].mean()), "mean_g": float(img[..., 1].mean()), "mean_b": float(img[..., 2].mean()),
        "mean_sphere": float(sphere.mean()), "sphere_pixels": int(on_sphere.sum()),
        "pixel_min": float(img.min()), "pixel_max": float(img.max()),
        "pixel_std": float(img.std()),
        "deviation_pct": 100.0 * (mean_all - 1.0),
        "tolerance_pct": 100.0 * FURNACE_TOL,
        "pass": abs(mean_all - 1.0) <= FURNACE_TOL,
        "ms": stats.get("ms"),
    }


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.sqrt(np.mean((a - b) ** 2)))


def fit_slope(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Least-squares slope and intercept of y against x, plus the slope's standard error."""
    x, y = np.log10(xs), np.log10(ys)
    n = len(x)
    sxx = float(((x - x.mean()) ** 2).sum())
    slope = float(((x - x.mean()) * (y - y.mean())).sum() / sxx)
    intercept = float(y.mean() - slope * x.mean())
    resid = y - (intercept + slope * x)
    se = float(math.sqrt((resid ** 2).sum() / (n - 2) / sxx)) if n > 2 else float("nan")
    return slope, intercept, se


def convergence(exe: Path, backend: str, res: int, levels: list[int], ref_spp: int, repeats: int, tmp: Path):
    refs = []
    for s in REF_SEEDS:
        d = tmp / f"ref_{s}"
        render(exe, "s1_cornell", backend, res, ref_spp, s, d)
        refs.append(read_beauty(d))
    ref, ref_b = refs
    ref_var = float(np.mean((ref - ref_b) ** 2) / 2.0)  # variance of one reference render, per value
    rows, ladder = [], []
    for i, spp in enumerate(levels):
        mses = []
        for k in range(repeats):
            seed = 100 * (i + 1) + k + 1
            d = tmp / f"s1_{spp}_{k}"
            render(exe, "s1_cornell", backend, res, spp, seed, d)
            img = read_beauty(d)
            if k == 0:
                ladder.append(img)
            mses.append(float(np.mean((img - ref) ** 2)))
        mse = float(np.mean(mses))
        rows.append({
            "scene": "s1_cornell", "width": res, "height": res, "spp": spp, "ref_spp": ref_spp, "repeats": repeats,
            "backend": backend,
            "rmse": math.sqrt(mse),
            "rmse_min": math.sqrt(min(mses)), "rmse_max": math.sqrt(max(mses)),
            "rmse_minus_ref_noise": math.sqrt(max(mse - ref_var, 0.0)),
            "ref_noise_rmse": math.sqrt(ref_var),
        })
    return rows, ref, ladder


def write_rows(out_dir: Path, name: str, rows: list[dict], env: dict, stamp: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    path = out_dir / f"{name}_{stamp}_{env['commit'][:8]}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date"] + keys + ENV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({"date": stamp, **r, **{k: env.get(k) for k in ENV_FIELDS}})
    shutil.copyfile(path, out_dir / f"{name}_latest.csv")
    print(f"wrote {rel(path)}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "e1")
    ap.add_argument("--backend", choices=["host", "cpu", "gpu"], default="cpu")
    ap.add_argument("--res", type=int, default=128, help="S1 image size (the PoC specifies 128)")
    ap.add_argument("--furnace-spp", type=int, default=1024)
    ap.add_argument("--ref-spp", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=4, help="independent seeds per spp level")
    ap.add_argument("--quick", action="store_true", help="small sizes for a smoke run (not PoC numbers)")
    args = ap.parse_args()

    levels = SPP_LEVELS
    if args.quick:
        args.res, args.furnace_spp, args.ref_spp, args.repeats = 32, 64, 256, 2
        levels = [1, 4, 16, 64]
        args.out = Path(tempfile.mkdtemp(prefix="lumen_e1_quick_"))
    exe = find_render(args.bin_dir)
    env = capture_env.capture()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if env.get("dirty"):
        print("warning: working tree is dirty; the logged commit does not describe this code", file=sys.stderr)

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        f = furnace(exe, args.backend, args.res, args.furnace_spp, tmp)
        rows, ref, ladder = convergence(exe, args.backend, args.res, levels, args.ref_spp, args.repeats, tmp)

    spp = [r["spp"] for r in rows]
    slope, icpt, se = fit_slope(spp, [r["rmse"] for r in rows])
    slope_c, icpt_c, se_c = fit_slope(spp, [max(r["rmse_minus_ref_noise"], 1e-12) for r in rows])
    slope_ok = SLOPE_LO <= slope <= SLOPE_HI
    for r in rows:
        r["fit_slope"], r["fit_slope_se"] = slope, se
    h1 = bool(f["pass"] and slope_ok)

    write_rows(args.out, "furnace", [f], env, stamp)
    write_rows(args.out, "rmse", rows, env, stamp)

    guide = [(spp[0], 10 ** (icpt + slope * math.log10(spp[0]))), (spp[-1], 10 ** (icpt + slope * math.log10(spp[-1])))]
    svg_loglog(args.out / "rmse_vs_spp.svg", f"E1: S1 RMSE vs spp (slope {slope:.3f})", "samples per pixel", "RMSE (linear radiance)",
               {"measured RMSE": [(r["spp"], r["rmse"]) for r in rows],
                "least-squares fit": guide,
                "ref noise removed": [(r["spp"], r["rmse_minus_ref_noise"]) for r in rows]})
    tiles = [tonemap(x) for x in ladder + [ref]]
    write_png(args.out / "s1_spp_ladder.png", np.concatenate(tiles, axis=1))
    print(f"wrote {rel(args.out / 's1_spp_ladder.png')}")

    write_summary(args.out / "summary.md", f, rows, slope, se, slope_c, se_c, h1, env, stamp, args, levels)
    print(f"\nE1 / H1: furnace mean {f['mean_all']:.6f} ({f['deviation_pct']:+.4f}%), slope {slope:.3f} +/- {se:.3f} -> "
          f"{'PASS' if h1 else 'FAIL'}")
    return 0 if h1 else 1


def write_summary(path: Path, f: dict, rows: list[dict], slope: float, se: float, slope_c: float, se_c: float,
                  h1: bool, env: dict, stamp: str, args, levels: list[int]) -> None:
    gpu = env.get("gpu") or "none (CPU run)"
    target = "RTX 4070 Ti SUPER" in str(env.get("gpu"))
    lines = [
        "# PoC E1: white furnace and RMSE-vs-spp (H1)", "",
        f"Run {stamp} at commit `{env['commit'][:12]}`" + (" (dirty tree)" if env.get("dirty") else "") +
        f", back end `{args.backend}`, CPU {env.get('cpu')} ({env.get('logical_cores')} logical cores), GPU {gpu}.", "",
        "" if target else "Development machine, not the PDD target GPU: the correctness verdict does not depend on the "
        "hardware, but re-run on the target machine before entering it in the results log (#21).", "",
        f"## Verdict: H1 **{'PASS' if h1 else 'FAIL'}**", "",
        "## A. White furnace (S0)", "",
        f"S0 at {f['width']}x{f['height']}, {f['spp']} spp, seed {f['seed']}. Target: mean within {f['tolerance_pct']:.0f}% of 1.0.", "",
        "| Quantity | Value |", "| --- | --- |",
        f"| Mean pixel value (all pixels, RGB) | {f['mean_all']:.6f} |",
        f"| Deviation from 1.0 | {f['deviation_pct']:+.4f}% |",
        f"| Mean per channel (R, G, B) | {f['mean_r']:.6f}, {f['mean_g']:.6f}, {f['mean_b']:.6f} |",
        f"| Mean over the {f['sphere_pixels']} sphere pixels | {f['mean_sphere']:.6f} |",
        f"| Pixel min / max | {f['pixel_min']:.6f} / {f['pixel_max']:.6f} |",
        f"| Result | **{'PASS' if f['pass'] else 'FAIL'}** |", "",
        "## B. RMSE vs spp (S1)", "",
        f"S1 at {rows[0]['width']}x{rows[0]['height']}; reference = one {rows[0]['ref_spp']}-spp render with its own seed; each row is "
        f"{rows[0]['repeats']} independent seeds (the RMSE is the root of the mean MSE). Linear radiance, all pixels and channels.", "",
        "| spp | RMSE | min-max over seeds | RMSE minus reference noise |", "| --- | --- | --- | --- |",
    ]
    lines += [f"| {r['spp']} | {r['rmse']:.5f} | {r['rmse_min']:.5f}-{r['rmse_max']:.5f} | {r['rmse_minus_ref_noise']:.5f} |" for r in rows]
    lines += [
        "", f"Reference noise (RMSE of one {rows[0]['ref_spp']}-spp render against the truth, from two independent renders): "
        f"{rows[0]['ref_noise_rmse']:.5f}.", "",
        f"- **Fitted slope of log10 RMSE vs log10 spp: {slope:.3f}** (standard error {se:.3f}, {len(rows)} points); "
        f"target [{SLOPE_LO}, {SLOPE_HI}]: **{'PASS' if SLOPE_LO <= slope <= SLOPE_HI else 'FAIL'}**.",
        f"- Supplementary (not the criterion): with the reference's own noise removed the slope is {slope_c:.3f} (standard error {se_c:.3f}).", "",
        "![RMSE vs spp](rmse_vs_spp.svg)", "",
        "![S1 at " + ", ".join(str(s) for s in levels) + " spp and the reference](s1_spp_ladder.png)", "",
        "## Notes", "",
        "- Images pass through half-float EXR files (relative step 2^-11, about 5e-4 at radiance 1); that is well below the RMSE values above "
        "and unbiased for the furnace mean.",
        f"- Every S0 pixel is within {max(1.0 - f['pixel_min'], f['pixel_max'] - 1.0):.1e} of 1.0, i.e. within the image format's resolution: with albedo 1 and a uniform "
        "environment the estimator has no variance on this scene, so part A tests energy conservation and normalisation, not noise; part B tests convergence.",
        f"- This run used the `{args.backend}` back end only. " + ("The GPU back end was not exercised; run `python tools/run_e1.py --backend gpu` on a CUDA machine."
                                                              if args.backend != "gpu" else "The CPU back end was not exercised in this run."),
        "- RMSE is of unclamped linear radiance, so single fireflies at low spp are included; that is intended (the metric sees them).",
        "- Raw rows: `furnace_latest.csv`, `rmse_latest.csv` (each row carries the commit hash and environment block).",
        "- If this fails, nothing downstream is trusted until it is fixed (issue #11).", "",
        f"Reproduce: `python tools/run_e1.py --backend {args.backend}`.", "",
    ]
    path.write_text("\n".join(line for line in lines if line is not None) + "\n")


if __name__ == "__main__":
    sys.exit(main())
