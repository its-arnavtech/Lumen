#!/usr/bin/env python3
"""PoC E7: end-to-end latency and effective speedup (hypothesis H6, issue #20).

    python tools/run_e7.py                                   # GPU sweep, quality ladder + 1-spp timing, no denoiser
    python tools/run_e7.py --denoised-root OUT --method unet # also score a denoiser and evaluate H6
    python tools/run_e7.py --quick --allow-emulated          # smoke run on a CPU-emulated build (not results)

What it does (PoC section E7), on S2 at 512x512:

 1. Renders the scene at 1, 2, 4, ... 256 spp (one seed, so the ladder is nested) on the GPU back end and
    scores every image against a 2048-spp reference rendered with its own seed (PSNR, SSIM, RMSE; the
    metrics of tools/lumen_metrics.py, the same ones tools/evaluate.py reports).
 2. Times the 1-spp GPU render: `lumen_bench throughput --spp 1 --repeats 20`, which warms up once and
    then takes the median of 20 CUDA-event-timed renders (synchronized; kernel time, excluding scene
    upload and the copy back to the host).
 3. Writes the 1-spp frame in the data-contract layout under <work-dir>/data/<scene>/0000/ (beauty_s0.exr,
    albedo/normal/depth.exr from a 16-spp pass, ref.exr, frame.json) so any denoiser that follows the
    contract can be run on it, e.g. `python tools/baselines.py run --data <work-dir>/data --out OUT`.
 4. The denoiser is a pluggable hook and is SKIPPED unless --denoised-root is given. With
    `--denoised-root OUT --method M`, OUT/M/<scene>/0000/denoised_s0.exr is scored against the reference
    and OUT/M/<scene>/0000/timing.json supplies t(denoise) (median_ms; --denoise-ms overrides it).
    Then: N = the smallest rendered spp whose plain render has at least the denoised PSNR (a log-spp
    interpolated N is reported too), and
        effective speedup = N x t(1 spp) / (t(1 spp) + t(denoise)).
    H6 passes when t(denoise) < 20 ms at 512x512 and the effective speedup is above 1. Whatever comes out is
    reported; a value below 1 is a legitimate finding.

Without a denoiser the run still yields everything that does not depend on one: the quality ladder, t(1 spp),
and a break-even table giving, for every spp N, the plain-render PSNR a denoiser has to reach and the
largest t(denoise) = (N - 1) x t(1 spp) at which speedup stays above 1.

Output goes to results/e7/ (psnr_*.csv, h6_*.csv, psnr_vs_spp.svg, summary.md); every CSV row carries the commit
hash and environment block (NFR-6), the device name and whether the numbers are valid for the target GPU.
Numbers from a CPU-emulated CUDA build (-DLUMEN_CUDA_EMU=ON) or from --backend cpu are never written under
results/. Run on a clean tree at the commit you want logged.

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
import lumen_metrics  # noqa: E402
from run_poc import ENV_FIELDS, rel  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LADDER = [1, 2, 4, 8, 16, 32, 64, 128, 256]
DENOISE_BUDGET_MS = 20.0  # H6: denoise time under 20 ms at 512x512
NOISY_SEED, AOV_SEED, REF_SEED = 1000, 2022, 2023  # the dataset convention (frame 0, base seed 1000)
METRICS = ("psnr_gamma", "psnr_linear")


# ----------------------------------------------------------------------------- the E7 arithmetic (unit-tested)
def ladder_up_to(spp_max: int) -> list[int]:
    out, s = [], 1
    while s <= spp_max:
        out.append(s)
        s *= 2
    return out


def discrete_n(spp: list[int], psnr: list[float], target: float) -> int | None:
    """Smallest rendered spp whose plain render reaches the target PSNR, or None if even the largest falls short."""
    for s, p in zip(spp, psnr):
        if p >= target:
            return s
    return None


def interpolated_n(spp: list[int], psnr: list[float], target: float) -> float | None:
    """N between two ladder points, linear in log2(spp) against PSNR (a finer estimate than discrete_n).

    Returns spp[0] when the first render already reaches the target and None when the last one does not.
    """
    for i, (s, p) in enumerate(zip(spp, psnr)):
        if p >= target:
            if i == 0:
                return float(s)
            s0, p0 = spp[i - 1], psnr[i - 1]
            if p == p0:
                return float(s)
            f = (target - p0) / (p - p0)
            return float(2 ** (math.log2(s0) + f * (math.log2(s) - math.log2(s0))))
    return None


def effective_speedup(n: float, t1_ms: float, t_denoise_ms: float) -> float:
    """PoC E7: N x t(1 spp) / (t(1 spp) + t(denoise))."""
    return n * t1_ms / (t1_ms + t_denoise_ms)


def h6_verdict(t_denoise_ms: float, speedup: float) -> bool:
    return t_denoise_ms < DENOISE_BUDGET_MS and speedup > 1.0


def breakeven_ms(n: int, t1_ms: float) -> float:
    """Largest t(denoise) for which a denoiser matching an N-spp render still has speedup >= 1."""
    return (n - 1) * t1_ms


def results_dir_allowed(out: Path, target_valid: bool) -> bool:
    """Numbers that are not valid for the target GPU (emulation, CPU) must not land in results/."""
    if target_valid:
        return True
    try:
        out.resolve().relative_to((REPO / "results").resolve())
    except ValueError:
        return True
    return False


# ----------------------------------------------------------------------------- running the renderer
def find_exe(bin_dir: Path, name: str) -> Path:
    for cand in (bin_dir / f"{name}.exe", bin_dir / name):
        if cand.exists():
            return cand
    raise SystemExit(f"{name} not found in {bin_dir}; build first (cmake --build build)")


def device_of(render_exe: Path) -> dict:
    """GPU name and whether it is the CPU emulation, from `lumen_render --version`."""
    out = subprocess.run([str(render_exe), "--version"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("gpu: "):
            name = line[5:].split(" (sm_")[0].strip()
            if name.startswith("no CUDA device"):
                return {"device": None, "emulated": False}
            return {"device": name, "emulated": "emulation" in name.lower()}
    return {"device": None, "emulated": False}  # CPU-only build


def run_render(exe: Path, scene: str, backend: str, res: int, spp: int, seed: int, exr: Path | None = None,
               out_dir: Path | None = None) -> dict:
    cmd = [str(exe), "--scene", scene, "--backend", backend, "--res", f"{res}x{res}", "--spp", str(spp),
           "--seed", str(seed), "--json"]
    if exr:
        cmd += ["--exr", str(exr)]
    if out_dir:
        cmd += ["--out-dir", str(out_dir)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def time_one_spp(bench: Path, scene: str, backend: str, res: int, repeats: int) -> dict:
    """Median of `repeats` synchronized renders at 1 spp after one warm-up render (lumen_bench throughput)."""
    want = "gpu" if backend == "gpu" else "cpu_all_threads"
    cmd = [str(bench), "throughput", "--scene", scene, "--res", str(res), "--spp", "1", "--repeats", str(repeats),
           "--backends", "gpu" if backend == "gpu" else "cpu"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    for r in rows:
        if r["backend"] == want:
            return r
    raise SystemExit(f"{' '.join(cmd)} produced no '{want}' row:\n{proc.stdout}")


def read_rgb(path: Path) -> np.ndarray:
    return lumen_exr.read_rgb(path).astype(np.float64)


# ----------------------------------------------------------------------------- the experiment
def render_ladder(render: Path, a: argparse.Namespace, ladder: list[int], work: Path) -> Path:
    """Renders the spp ladder, the AOV pass and the reference; lays out the 1-spp frame for a denoiser."""
    work.mkdir(parents=True, exist_ok=True)
    frame = work / "data" / scene_label(a.scene) / "0000"
    frame.mkdir(parents=True, exist_ok=True)
    params = {"scene": a.scene, "res": a.res, "backend": a.backend, "ladder": ladder, "ref_spp": a.ref_spp,
              "aov_spp": a.aov_spp, "seeds": [NOISY_SEED, AOV_SEED, REF_SEED]}
    stamp_file = work / "render_params.json"
    reuse = a.reuse and stamp_file.is_file() and json.loads(stamp_file.read_text()) == params
    for s in ladder:
        p = work / f"spp{s}.exr"
        if not (reuse and p.is_file()):
            run_render(render, a.scene, a.backend, a.res, s, NOISY_SEED, exr=p)
        print(f"  {s:>4} spp", flush=True)
    if not (reuse and (frame / "ref.exr").is_file()):
        print(f"  reference {a.ref_spp} spp", flush=True)
        run_render(render, a.scene, a.backend, a.res, a.ref_spp, REF_SEED, exr=frame / "ref.exr")
    if not (reuse and (frame / "albedo.exr").is_file()):
        aov = work / "aov"
        run_render(render, a.scene, a.backend, a.res, a.aov_spp, AOV_SEED, out_dir=aov)
        for n in ("albedo", "normal", "depth"):
            shutil.copyfile(aov / f"{n}.exr", frame / f"{n}.exr")
    shutil.copyfile(work / "spp1.exr", frame / "beauty_s0.exr")
    (frame / "frame.json").write_text(json.dumps({
        "scene": a.scene, "frame": 0, "width": a.res, "height": a.res, "noisy_spp": 1, "ref_spp": a.ref_spp,
        "aov_spp": a.aov_spp, "noisy_seed": NOISY_SEED, "aov_seed": AOV_SEED, "ref_seed": REF_SEED,
        "source": "tools/run_e7.py"}, indent=2) + "\n")
    stamp_file.write_text(json.dumps(params))
    return frame


def score_ladder(work: Path, frame: Path, ladder: list[int]) -> list[dict]:
    ref = read_rgb(frame / "ref.exr")
    rows = []
    for s in ladder:
        m = lumen_metrics.image_metrics(read_rgb(work / f"spp{s}.exr"), ref)
        rows.append({"spp": s, **{k: float(v) for k, v in m.items()}})
        print(f"  {s:>4} spp: PSNR {m['psnr_gamma']:.2f} dB (gamma), {m['psnr_linear']:.2f} dB (linear), "
              f"SSIM {m['ssim_gamma']:.4f}", flush=True)
    return rows


def load_denoiser(root: Path, method: str, scene: str, ref: np.ndarray, override_ms: float | None) -> dict:
    d = root / method / scene / "0000"
    img = d / "denoised_s0.exr"
    if not img.is_file():
        raise SystemExit(f"{img} not found: run the denoiser on <work-dir>/data and write its output to {root}/{method}/")
    metrics = lumen_metrics.image_metrics(read_rgb(img), ref)
    timing = json.loads((d / "timing.json").read_text()) if (d / "timing.json").is_file() else {}
    ms = override_ms if override_ms is not None else timing.get("median_ms")
    if ms is None:
        raise SystemExit(f"no denoise time: {d / 'timing.json'} has no median_ms and --denoise-ms was not given")
    device = str(timing.get("device", "unknown"))
    synchronized = bool(timing.get("synchronized", False)) if override_ms is None else True
    on_gpu = device.lower() not in ("cpu", "unknown", "")
    return {"method": method, "metrics": {k: float(v) for k, v in metrics.items()}, "ms": float(ms), "device": device,
            "synchronized": synchronized, "valid_for_h6": bool(on_gpu and synchronized)}


def evaluate_h6(rows: list[dict], t1_ms: float, den: dict, metric: str) -> dict:
    spp = [r["spp"] for r in rows]
    psnr = [r[metric] for r in rows]
    target = den["metrics"][metric]
    n_d = discrete_n(spp, psnr, target)
    n_i = interpolated_n(spp, psnr, target)
    reached = n_d is not None
    n_used = n_d if reached else spp[-1]  # a lower bound when the ladder tops out
    sp = effective_speedup(n_used, t1_ms, den["ms"])
    sp_i = effective_speedup(n_i, t1_ms, den["ms"]) if n_i is not None else None
    return {"metric": metric, "denoised_psnr": target, "n_discrete": n_d, "n_interpolated": n_i,
            "n_is_lower_bound": not reached, "speedup": sp, "speedup_interpolated": sp_i,
            "denoise_ms": den["ms"], "pass_h6": h6_verdict(den["ms"], sp)}


# ----------------------------------------------------------------------------- outputs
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


def svg_psnr(path: Path, title: str, rows: list[dict], metric: str, denoised: float | None, label: str) -> None:
    """PSNR against log2(spp); the denoised 1-spp PSNR (if any) is a dashed horizontal line."""
    W, H, L, R, T, B = 640, 420, 70, 40, 40, 60
    xs = [math.log2(r["spp"]) for r in rows]
    ys = [r[metric] for r in rows] + ([denoised] if denoised is not None else [])
    y0, y1 = math.floor(min(ys) / 5) * 5, math.ceil(max(ys) / 5) * 5
    y1 = max(y1, y0 + 5)
    x0, x1 = min(xs), max(max(xs), min(xs) + 1)

    def X(v):
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    def Y(v):
        return H - B - (v - y0) / (y1 - y0) * (H - T - B)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{W / 2}" y="22" text-anchor="middle" font-size="15">{title}</text>']
    for r in rows:
        out.append(f'<line x1="{X(math.log2(r["spp"]))}" y1="{T}" x2="{X(math.log2(r["spp"]))}" y2="{H - B}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{X(math.log2(r["spp"]))}" y="{H - B + 18}" text-anchor="middle">{r["spp"]}</text>')
    for v in range(int(y0), int(y1) + 1, 5):
        out.append(f'<line x1="{L}" y1="{Y(v)}" x2="{W - R}" y2="{Y(v)}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{L - 8}" y="{Y(v) + 4}" text-anchor="end">{v}</text>')
    out.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="#111"/>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 18}" text-anchor="middle">samples per pixel (plain render)</text>')
    out.append(f'<text transform="translate(20,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle">PSNR vs 2048-spp reference (dB, {metric.split("_")[1]})</text>')
    pts = " ".join(f"{X(x):.1f},{Y(r[metric]):.1f}" for x, r in zip(xs, rows))
    out.append(f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{pts}"/>')
    out += [f'<circle cx="{X(x):.1f}" cy="{Y(r[metric]):.1f}" r="3.5" fill="#2563eb"/>' for x, r in zip(xs, rows)]
    if denoised is not None:
        out.append(f'<line x1="{L}" y1="{Y(denoised)}" x2="{W - R}" y2="{Y(denoised)}" stroke="#dc2626" '
                   f'stroke-width="2" stroke-dasharray="6 4"/>')
        out.append(f'<text x="{W - R - 4}" y="{Y(denoised) - 6}" text-anchor="end" fill="#dc2626">{label}: {denoised:.2f} dB</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))
    print(f"wrote {rel(path)}")


def fnum(v, digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}"


def write_summary(path: Path, a: argparse.Namespace, rows: list[dict], timing: dict, dev: dict, den: dict | None,
                  h6: dict | None, target_valid: bool, env: dict, stamp: str) -> None:
    t1 = timing["ms_median"]
    metric = a.metric
    L = ["# E7: end-to-end latency and effective speedup (H6, issue #20)", "",
         f"{stamp}, commit `{env['commit'][:8]}`{' (dirty tree)' if env.get('dirty') else ''}, "
         f"scene {a.scene} at {a.res}x{a.res}, reference {a.ref_spp} spp.", ""]
    if not target_valid:
        L += [f"> **Not a result for the target GPU.** Device: {dev['device'] or a.backend}"
              f"{' (CPU emulation of CUDA)' if dev['emulated'] else ''}. These numbers check the pipeline only and are not logged "
              "under results/.", ""]
    L += [f"Device: {dev['device'] or 'cpu'}; t(1 spp) is the render kernel time (CUDA events, synchronized, median of "
          f"{timing['repeats']} after one warm-up), excluding scene upload and the copy back to the host.", "",
          "## Plain render quality against the reference", "",
          "| spp | PSNR gamma (dB) | PSNR linear (dB) | SSIM gamma | RMSE linear | break-even t(denoise) (ms) |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['spp']} | {r['psnr_gamma']:.2f} | {r['psnr_linear']:.2f} | {r['ssim_gamma']:.4f} | "
                 f"{r['rmse_linear']:.5f} | {fnum(breakeven_ms(r['spp'], t1))} |")
    L += ["", f"t(1 spp) = {t1:.3f} ms (min {timing['ms_min']:.3f}, max {timing['ms_max']:.3f}), "
          f"{timing['mrays_per_s']:.1f} Mrays/s. The last column is (N - 1) x t(1 spp): the largest denoise time at which a "
          f"denoiser that matches an N-spp render still has an effective speedup of at least 1; H6 also needs "
          f"t(denoise) < {DENOISE_BUDGET_MS:.0f} ms.", "", "![PSNR vs spp](psnr_vs_spp.svg)", "", "## H6", ""]
    if den is None:
        L += ["**Skipped: no denoiser output supplied.** The denoiser is a pluggable hook. To finish E7:", "",
              f"1. run a denoiser on `{rel(Path(a.work_dir))}/data` (data-contract layout, one frame, 1 spp), e.g. "
              f"`python tools/baselines.py run --data {rel(Path(a.work_dir))}/data --out OUT --methods bilateral`;",
              "2. `python tools/run_e7.py --reuse --denoised-root OUT --method <name>` re-scores it against the same "
              "reference and reports N and the effective speedup.", "",
              "t(denoise) must come from a synchronized GPU timing at 512x512 (`timing.json`: `median_ms`, `device`, "
              "`synchronized: true`); anything else is flagged below as not valid for H6."]
    else:
        L += [f"Denoiser `{den['method']}` on device `{den['device']}`, t(denoise) = {den['ms']:.3f} ms "
              f"({'synchronized' if den['synchronized'] else 'NOT synchronized'}); denoised 1-spp {metric} = "
              f"{h6['denoised_psnr']:.2f} dB (SSIM gamma {den['metrics']['ssim_gamma']:.4f}).", ""]
        nd, ni = h6["n_discrete"], h6["n_interpolated"]
        if h6["n_is_lower_bound"]:
            L.append(f"N: no plain render up to {rows[-1]['spp']} spp reaches the denoised PSNR, so N > {rows[-1]['spp']}; "
                     f"the speedup below is a lower bound.")
        else:
            L.append(f"N = {nd} spp (smallest rendered spp that reaches the denoised PSNR); interpolated N = {fnum(ni, 1)}.")
        L += ["", f"**Effective speedup = {h6['speedup']:.2f}x**" +
              (" (lower bound)" if h6["n_is_lower_bound"] else "") +
              (f" (interpolated N: {h6['speedup_interpolated']:.2f}x)" if h6["speedup_interpolated"] is not None else "") +
              f" = N x {t1:.3f} / ({t1:.3f} + {den['ms']:.3f}).", ""]
        verdict = "PASS" if h6["pass_h6"] else "FAIL"
        if h6["valid"]:
            L.append(f"H6 (t(denoise) < {DENOISE_BUDGET_MS:.0f} ms and speedup > 1): **{verdict}**.")
        else:
            why = []
            if not target_valid:
                why.append("the renders were not made on the target GPU")
            if not den["valid_for_h6"]:
                why.append(f"the denoiser timing is not a synchronized GPU timing (device `{den['device']}`, "
                           f"synchronized={den['synchronized']})")
            L.append(f"H6 (t(denoise) < {DENOISE_BUDGET_MS:.0f} ms and speedup > 1): **not evaluated**, because "
                     f"{' and '.join(why)}. The arithmetic above would give {verdict}; it only shows that the pipeline works.")
    L += ["", "## Reproduce", "",
          "`python tools/run_e7.py` on a machine with the GPU build (`cmake -DLUMEN_CUDA=ON`), clean tree, then commit "
          "`results/e7/`. Seeds: noisy {0}, AOV {1}, reference {2}; one noisy seed, so the spp ladder is nested (each image "
          "contains the samples of the one before).".format(NOISY_SEED, AOV_SEED, REF_SEED), "",
          f"Environment: {env.get('gpu')}, driver {env.get('driver')}, CUDA {env.get('cuda_toolkit')}, {env.get('cpu')}, "
          f"{env.get('os')}."]
    path.write_text("\n".join(L) + "\n")
    print(f"wrote {rel(path)}")


def scene_label(scene: str) -> str:
    """Directory name for a scene: a built-in name as given, a JSON scene file by its stem."""
    return Path(scene).stem if scene.lower().endswith(".json") else scene


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--work-dir", type=Path, default=REPO / "build" / "e7", help="renders and the denoiser input frame")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "e7")
    ap.add_argument("--scene", default="s2_mirror_glass")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--spp-max", type=int, default=256, help="largest plain render (the ladder is 1, 2, 4, ... spp-max)")
    ap.add_argument("--ref-spp", type=int, default=2048)
    ap.add_argument("--aov-spp", type=int, default=16, help="samples for the guide pass handed to the denoiser")
    ap.add_argument("--repeats", type=int, default=20, help="timed runs of the 1-spp render (after one warm-up)")
    ap.add_argument("--backend", choices=["gpu", "cpu"], default="gpu",
                    help="gpu is the experiment; cpu only checks the pipeline and never writes under results/")
    ap.add_argument("--allow-emulated", action="store_true", help="accept a CPU-emulated CUDA build (never written under results/)")
    ap.add_argument("--reuse", action="store_true", help="reuse renders in --work-dir made with the same parameters")
    ap.add_argument("--denoised-root", type=Path, help="denoiser outputs: <root>/<method>/<scene>/0000/{denoised_s0.exr,timing.json}")
    ap.add_argument("--method", help="method directory name under --denoised-root")
    ap.add_argument("--denoise-ms", type=float, help="t(denoise) in ms, overriding timing.json")
    ap.add_argument("--metric", choices=METRICS, default="psnr_gamma", help="PSNR used to find N")
    ap.add_argument("--quick", action="store_true", help="small sizes for a smoke run (not PoC numbers)")
    a = ap.parse_args()
    if bool(a.denoised_root) != bool(a.method):
        ap.error("--denoised-root and --method go together")
    if a.quick:
        a.res, a.spp_max, a.ref_spp, a.aov_spp, a.repeats = 64, 16, 128, 4, 5

    render = find_exe(a.bin_dir, "lumen_render")
    bench = find_exe(a.bin_dir, "lumen_bench")
    dev = device_of(render)
    if a.backend == "gpu":
        if dev["device"] is None:
            raise SystemExit("no CUDA device: this is a CPU-only build or no GPU is visible. E7 times the GPU; build with "
                             "-DLUMEN_CUDA=ON on the GPU machine (or --backend cpu / --allow-emulated for a pipeline check).")
        if dev["emulated"] and not a.allow_emulated:
            raise SystemExit(f"the CUDA back end here is a CPU emulation ({dev['device']}); pass --allow-emulated to run "
                             "it as a pipeline check (its numbers are never written under results/).")
    target_valid = a.backend == "gpu" and not dev["emulated"] and dev["device"] is not None
    if a.quick and a.out == REPO / "results" / "e7":
        a.out = Path(tempfile.mkdtemp(prefix="lumen_e7_quick_"))
    if not results_dir_allowed(a.out, target_valid):
        raise SystemExit(f"refusing to write numbers that are not valid for the target GPU under {a.out}; "
                         "pass --out <dir outside results/>")
    env = capture_env.capture()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if env.get("dirty"):
        print("warning: working tree is dirty; the logged commit does not describe this code", file=sys.stderr)

    ladder = ladder_up_to(a.spp_max)
    print(f"E7 on {a.scene} {a.res}x{a.res}, backend {a.backend}, device {dev['device'] or 'cpu'}")
    frame = render_ladder(render, a, ladder, a.work_dir)
    rows = score_ladder(a.work_dir, frame, ladder)
    timing = time_one_spp(bench, a.scene, a.backend, a.res, a.repeats)
    t1 = timing["ms_median"]
    print(f"t(1 spp) = {t1:.3f} ms (median of {timing['repeats']}, min {timing['ms_min']:.3f}, max {timing['ms_max']:.3f})")

    den = h6 = None
    if a.denoised_root:
        den = load_denoiser(a.denoised_root, a.method, scene_label(a.scene), read_rgb(frame / "ref.exr"), a.denoise_ms)
        h6 = evaluate_h6(rows, t1, den, a.metric)
        h6["valid"] = bool(target_valid and den["valid_for_h6"])
    else:
        print("denoiser: SKIPPED (no --denoised-root); writing the quality ladder, t(1 spp) and the break-even table")

    common = {"scene": a.scene, "width": a.res, "height": a.res, "backend": a.backend, "device": dev["device"] or "cpu",
              "emulated": dev["emulated"], "valid_for_target_gpu": target_valid}
    for r in rows:
        r.update(common, t1spp_ms=t1, breakeven_denoise_ms=breakeven_ms(r["spp"], t1))
    h6row = {**common, "ref_spp": a.ref_spp, "t1spp_ms_median": t1, "t1spp_ms_min": timing["ms_min"],
             "t1spp_ms_max": timing["ms_max"], "t1spp_repeats": timing["repeats"], "mrays_per_s": timing["mrays_per_s"],
             "denoiser": "skipped"}
    if den is not None:
        h6row.update(denoiser=den["method"], denoiser_device=den["device"], denoiser_synchronized=den["synchronized"],
                     denoiser_timing_valid=den["valid_for_h6"], denoise_ms=den["ms"], metric=h6["metric"],
                     denoised_psnr=h6["denoised_psnr"], denoised_ssim_gamma=den["metrics"]["ssim_gamma"],
                     n_discrete=h6["n_discrete"], n_interpolated=h6["n_interpolated"],
                     n_is_lower_bound=h6["n_is_lower_bound"], effective_speedup=h6["speedup"],
                     effective_speedup_interpolated=h6["speedup_interpolated"],
                     h6_valid=h6["valid"], pass_h6=h6["pass_h6"] if h6["valid"] else None)
    write_rows(a.out, "psnr", rows, env, stamp)
    write_rows(a.out, "h6", [h6row], env, stamp)
    svg_psnr(a.out / "psnr_vs_spp.svg", f"E7: {a.scene} {a.res}x{a.res} plain render quality", rows, a.metric,
             h6["denoised_psnr"] if h6 else None, f"denoised 1 spp ({a.method})" if h6 else "")
    write_summary(a.out / "summary.md", a, rows, timing, dev, den, h6, target_valid, env, stamp)

    if h6 is None:
        print("\nE7: quality ladder and t(1 spp) recorded; H6 not evaluated (denoiser skipped)")
        return 0
    verdict = ("PASS" if h6["pass_h6"] else "FAIL") if h6["valid"] else (
        f"not evaluated (renders or denoiser timing not from the target GPU; arithmetic gives "
        f"{'PASS' if h6['pass_h6'] else 'FAIL'})")
    print(f"\nE7 / H6: N = {h6['n_discrete']}{' (lower bound, > ' + str(rows[-1]['spp']) + ')' if h6['n_is_lower_bound'] else ''}, "
          f"effective speedup {h6['speedup']:.2f}x, t(denoise) {den['ms']:.2f} ms -> {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
