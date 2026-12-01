#!/usr/bin/env python3
"""Classical denoising baselines (FR-10, issue #19): Gaussian, joint bilateral, edge-avoiding a-trous.

    python tools/baselines.py run   --data DATA --out OUT [--split val] [--method all] [--seeds 0 1]
    python tools/baselines.py bench [--res 512] [--repeats 5]      # runtime at 512x512, writes a CSV

`run` reads every frame of DATA (data-contract layout; `--split`, `--scenes`, `--frames A:B` select a subset),
denoises each noisy render `beauty_s<k>.exr` and writes `OUT/<method>/<scene>/<frame>/denoised_s<k>.exr` plus
`timing.json` (median denoise ms per image), the layout the evaluation harness (#25) and the replay viewer
(#26) read.

Methods (all NumPy, CPU, no external dependencies; parameters in PARAMS, documented in docs/BASELINES.md):

* gaussian   separable Gaussian blur of the noisy image. No guides.
* bilateral  joint bilateral filter: spatial Gaussian x normal weight x relative-depth weight. Guided by normal
             and depth only, as the issue asks; the noisy colour is not used for the weights.
* atrous     edge-avoiding a-trous wavelet filter (Dammertz et al. 2010): B3-spline kernel with growing hole
             spacing, edge-stopping on the filtered colour (strength falling by 2 per level), normal, relative
             depth and albedo. The image is divided by the albedo before filtering and multiplied back after
             (demodulation), so texture detail is not blurred.

The default parameters were tuned on the validation scene only (tools/tune_baselines.py, docs/BASELINES.md).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_env  # noqa: E402
import lumen_data  # noqa: E402
import lumen_exr  # noqa: E402

REPO = Path(__file__).resolve().parent.parent

# Defaults; tools/tune_baselines.py rewrites the tuned values in PARAMS_JSON.
PARAMS: dict[str, dict[str, float]] = {
    "gaussian": {"sigma": 1.5},
    "bilateral": {"radius": 5, "sigma_spatial": 3.0, "sigma_normal": 0.3, "sigma_depth": 0.05},
    "atrous": {"iterations": 5, "sigma_colour": 1.0, "sigma_normal": 0.3, "sigma_depth": 0.05, "sigma_albedo": 0.3},
}
PARAMS_JSON = Path(__file__).resolve().parent / "baseline_params.json"
METHODS = list(PARAMS)


def load_params() -> dict[str, dict[str, float]]:
    params = {m: dict(p) for m, p in PARAMS.items()}
    if PARAMS_JSON.is_file():
        for m, p in json.loads(PARAMS_JSON.read_text()).get("params", {}).items():
            if m in params:
                params[m].update(p)
    return params


def _pad(x: np.ndarray, r: int) -> np.ndarray:
    pad = ((r, r), (r, r)) + ((0, 0),) * (x.ndim - 2)
    return np.pad(x, pad, mode="edge")


def _shift(p: np.ndarray, r: int, dy: int, dx: int) -> np.ndarray:
    h, w = p.shape[0] - 2 * r, p.shape[1] - 2 * r
    return p[r + dy:r + dy + h, r + dx:r + dx + w]


def gaussian(image: np.ndarray, sigma: float = 1.5, **_) -> np.ndarray:
    """Separable Gaussian blur, kernel radius ceil(3 sigma), edge-replicated border."""
    if sigma <= 0:
        return image.copy()
    r = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2.0 * sigma * sigma))
    k /= k.sum()
    x = image.astype(np.float32)
    for axis in (0, 1):
        p = np.moveaxis(_pad1(x, r, axis), axis, 0)
        out = sum(k[i] * p[i:i + x.shape[axis]] for i in range(2 * r + 1))
        x = np.moveaxis(out, 0, axis)
    return x.astype(np.float32)


def _pad1(x: np.ndarray, r: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * x.ndim
    pad[axis] = (r, r)
    return np.pad(x, pad, mode="edge")


def _guide_weights(n_c, n_p, z_c, z_p, sigma_normal, sigma_depth):
    """Edge-stopping weights between a centre pixel (c) and a neighbour (p): normal and relative depth."""
    dn = n_c - n_p
    w = np.exp(-np.sum(dn * dn, axis=-1) / (2.0 * sigma_normal ** 2))
    dz = np.abs(z_c - z_p) / (0.5 * (z_c + z_p) + 1e-4)
    return w * np.exp(-(dz * dz) / (2.0 * sigma_depth ** 2))


def bilateral(image: np.ndarray, normal: np.ndarray, depth: np.ndarray, radius: int = 5, sigma_spatial: float = 3.0,
              sigma_normal: float = 0.3, sigma_depth: float = 0.05, **_) -> np.ndarray:
    """Joint bilateral filter guided by normal and relative depth (no colour term)."""
    radius = int(radius)
    img = _pad(image.astype(np.float32), radius)
    nrm = _pad(normal.astype(np.float32), radius)
    dep = _pad(depth.astype(np.float32), radius)
    num = np.zeros_like(image, dtype=np.float32)
    den = np.zeros(image.shape[:2], dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ws = np.exp(-(dy * dy + dx * dx) / (2.0 * sigma_spatial ** 2))
            w = ws * _guide_weights(normal, _shift(nrm, radius, dy, dx), depth, _shift(dep, radius, dy, dx),
                                    sigma_normal, sigma_depth)
            num += w[..., None] * _shift(img, radius, dy, dx)
            den += w
    return (num / den[..., None]).astype(np.float32)


_B3 = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16.0


def atrous(image: np.ndarray, albedo: np.ndarray, normal: np.ndarray, depth: np.ndarray, iterations: int = 5,
           sigma_colour: float = 1.0, sigma_normal: float = 0.3, sigma_depth: float = 0.05,
           sigma_albedo: float = 0.3, **_) -> np.ndarray:
    """Edge-avoiding a-trous wavelet filter on the demodulated image (Dammertz et al. 2010)."""
    alb = np.maximum(albedo.astype(np.float32), 1e-3)
    c = image.astype(np.float32) / alb
    for i in range(int(iterations)):
        step = 2 ** i
        r = 2 * step
        cp, np_, zp, ap = _pad(c, r), _pad(normal.astype(np.float32), r), _pad(depth.astype(np.float32), r), _pad(alb, r)
        sc = sigma_colour * 2.0 ** (-i)  # colour edge-stopping tightens at coarser levels
        num = np.zeros_like(c)
        den = np.zeros(c.shape[:2], dtype=np.float32)
        for a in range(5):
            for b in range(5):
                dy, dx = (a - 2) * step, (b - 2) * step
                cq = _shift(cp, r, dy, dx)
                dc = c - cq
                w = _B3[a] * _B3[b]
                w = w * np.exp(-np.sum(dc * dc, axis=-1) / (2.0 * sc * sc))
                w = w * _guide_weights(normal, _shift(np_, r, dy, dx), depth, _shift(zp, r, dy, dx), sigma_normal, sigma_depth)
                da = alb - _shift(ap, r, dy, dx)
                w = w * np.exp(-np.sum(da * da, axis=-1) / (2.0 * sigma_albedo ** 2))
                num += w[..., None] * cq
                den += w
        c = num / np.maximum(den, 1e-12)[..., None]
    return (c * alb).astype(np.float32)


def denoise(method: str, noisy: np.ndarray, guides: dict[str, np.ndarray], params: dict | None = None) -> np.ndarray:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    p = dict(load_params()[method] if params is None else params)
    if method == "gaussian":
        return gaussian(noisy, **p)
    if method == "bilateral":
        return bilateral(noisy, guides["normal"], guides["depth"], **p)
    return atrous(noisy, guides["albedo"], guides["normal"], guides["depth"], **p)


def run(data: Path, out: Path, methods: list[str], split: str | None, scenes: list[str] | None,
        frame_range: tuple[int, int] | None, seeds: list[int] | None, repeats: int = 1) -> dict[str, int]:
    params = load_params()
    commit = capture_env.capture().get("commit")
    counts = {m: 0 for m in methods}
    frames = lumen_data.list_frames(data, split, scenes, frame_range)
    if not frames:
        raise SystemExit(f"no frames found in {data} (split {split}, scenes {scenes}, frames {frame_range})")
    for scene, frame, fdir in frames:
        guides = lumen_data.read_guides(fdir)
        use = seeds if seeds is not None else lumen_data.noisy_seeds(fdir)
        noisy = {k: lumen_exr.read_rgb(fdir / f"beauty_s{k}.exr").astype(np.float32) for k in use}
        for m in methods:
            od = out / m / scene / frame
            od.mkdir(parents=True, exist_ok=True)
            times = []
            for k, img in noisy.items():
                t = []
                for _ in range(max(1, repeats)):
                    t0 = time.perf_counter()
                    res = denoise(m, img, guides, params[m])
                    t.append((time.perf_counter() - t0) * 1000.0)
                times.append(statistics.median(t))
                lumen_exr.write_rgb(od / f"denoised_s{k}.exr", res)
            (od / "timing.json").write_text(json.dumps({
                "method": m, "params": params[m], "seeds": list(noisy), "shape": list(next(iter(noisy.values())).shape[:2]),
                "device": "cpu", "synchronized": True, "repeats": max(1, repeats),
                "median_ms": statistics.median(times), "min_ms": min(times), "max_ms": max(times), "commit_hash": commit},
                indent=2) + "\n")
            counts[m] += len(noisy)
        print(f"{scene}/{frame}: {', '.join(methods)}", flush=True)
    return counts


def bench(res: int, repeats: int, out_dir: Path, bin_dir: Path) -> None:
    exe = next((c for c in (bin_dir / "lumen_render.exe", bin_dir / "lumen_render") if c.exists()), None)
    if exe is None:
        raise SystemExit(f"lumen_render not found in {bin_dir}; build first")
    env = capture_env.capture()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = []
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        subprocess.run([str(exe), "--scene", "s1_cornell", "--backend", "cpu", "--res", f"{res}x{res}", "--spp", "1",
                        "--out-dir", str(d)], check=True, capture_output=True)
        noisy = lumen_exr.read_rgb(d / "beauty.exr").astype(np.float32)
        g = {"albedo": lumen_exr.read_rgb(d / "albedo.exr").astype(np.float32),
             "normal": lumen_exr.read_rgb(d / "normal.exr").astype(np.float32),
             "depth": lumen_exr.read_channel(d / "depth.exr").astype(np.float32)}
        params = load_params()
        for m in METHODS:
            denoise(m, noisy, g, params[m])  # warm-up
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                denoise(m, noisy, g, params[m])
                ts.append((time.perf_counter() - t0) * 1000.0)
            rows.append({"date": stamp, "method": m, "width": res, "height": res, "repeats": repeats,
                         "median_ms": statistics.median(ts), "min_ms": min(ts), "max_ms": max(ts),
                         "params": json.dumps(params[m]), "commit": env["commit"], "dirty": env["dirty"],
                         "cpu": env.get("cpu"), "logical_cores": env.get("logical_cores"), "os": env.get("os"),
                         "note": "NumPy, single process, 1 spp S1 frame; not target hardware"})
            print(f"{m}: median {rows[-1]['median_ms']:.0f} ms at {res}x{res}")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"runtime_{stamp}_{env['commit'][:8]}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "runtime_latest.csv").write_text(path.read_text())
    print(f"wrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="denoise a dataset with the baselines")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--method", nargs="+", default=["all"], choices=["all"] + METHODS)
    r.add_argument("--split", default=None)
    r.add_argument("--scenes", nargs="*")
    r.add_argument("--frames", default=None, help="A:B frame range, end exclusive")
    r.add_argument("--seeds", nargs="*", type=int, default=None, help="noisy seeds to denoise (default: all present)")
    r.add_argument("--repeats", type=int, default=1, help="timing repeats per image (median is logged)")
    b = sub.add_parser("bench", help="runtime at 512x512 on a rendered S1 frame")
    b.add_argument("--res", type=int, default=512)
    b.add_argument("--repeats", type=int, default=5)
    b.add_argument("--out", type=Path, default=REPO / "results" / "baselines")
    b.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    args = ap.parse_args()
    if args.cmd == "run":
        fr = tuple(int(x) for x in args.frames.split(":")) if args.frames else None
        methods = METHODS if "all" in args.method else args.method
        counts = run(args.data, args.out, methods, args.split, args.scenes, fr, args.seeds, args.repeats)
        print(json.dumps({"images_per_method": counts}))
    else:
        bench(args.res, args.repeats, args.out, args.bin_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
