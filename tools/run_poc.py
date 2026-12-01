#!/usr/bin/env python3
"""Run PoC experiments E2-E4 and log them under results/ (PDD NFR-6).

    python tools/run_poc.py e2 e3 e4            # PoC sizes (several minutes)
    python tools/run_poc.py e4 --quick          # small smoke run
    python tools/run_poc.py --summarize         # rebuild the summary from results/eN/latest.csv

Each experiment calls build/apps/lumen_bench, which prints one JSON object per
measurement. This driver adds the environment block (commit, GPU, driver,
CUDA, CPU, OS) to every row, writes results/eN/eN_<timestamp>_<sha>.csv plus
results/eN/latest.csv, draws the E4 time-per-ray plot, and evaluates the
PoC pass criteria for H2-H4 into results/poc_e2_e4_summary.md.

Standard library only.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_env  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ENV_FIELDS = ["commit", "dirty", "gpu", "driver", "cuda_toolkit", "cpu", "logical_cores", "os"]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def find_bench(bin_dir: Path) -> Path:
    for cand in (bin_dir / "lumen_bench.exe", bin_dir / "lumen_bench"):
        if cand.exists():
            return cand
    raise SystemExit(f"lumen_bench not found in {bin_dir}; build first (cmake --build build)")


def run_bench(bench: Path, args: list[str]) -> list[dict]:
    print("$", bench.name, " ".join(args), flush=True)
    proc = subprocess.run([str(bench), *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"lumen_bench failed:\n{proc.stdout}\n{proc.stderr}")
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    for r in rows:
        print("  ", json.dumps(r))
    return rows


def write_csv(out_dir: Path, name: str, rows: list[dict], env: dict, stamp: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    fields = ["date"] + keys + ENV_FIELDS
    path = out_dir / f"{name}_{stamp}_{env['commit'][:8]}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            row = {"date": stamp, **r, **{k: env.get(k) for k in ENV_FIELDS}}
            w.writerow(row)
    shutil.copyfile(path, out_dir / "latest.csv")
    print(f"wrote {rel(path)}")
    return path


def svg_loglog(path: Path, title: str, xlabel: str, ylabel: str, series: dict[str, list[tuple[float, float]]]) -> None:
    """Minimal dependency-free log-log line chart."""
    W, H, L, R, T, B = 640, 420, 80, 170, 40, 60
    pts = [p for s in series.values() for p in s if p[0] > 0 and p[1] > 0]
    if not pts:
        return
    x0, x1 = math.floor(math.log10(min(p[0] for p in pts))), math.ceil(math.log10(max(p[0] for p in pts)))
    y0, y1 = math.floor(math.log10(min(p[1] for p in pts))), math.ceil(math.log10(max(p[1] for p in pts)))
    x1, y1 = max(x1, x0 + 1), max(y1, y0 + 1)

    def X(v):
        return L + (math.log10(v) - x0) / (x1 - x0) * (W - L - R)

    def Y(v):
        return H - B - (math.log10(v) - y0) / (y1 - y0) * (H - T - B)

    colors = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="{W / 2}" y="22" text-anchor="middle" font-size="15">{title}</text>']
    for e in range(x0, x1 + 1):
        out.append(f'<line x1="{X(10**e)}" y1="{T}" x2="{X(10**e)}" y2="{H - B}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{X(10**e)}" y="{H - B + 18}" text-anchor="middle">1e{e}</text>')
    for e in range(y0, y1 + 1):
        out.append(f'<line x1="{L}" y1="{Y(10**e)}" x2="{W - R}" y2="{Y(10**e)}" stroke="#e5e7eb"/>')
        out.append(f'<text x="{L - 8}" y="{Y(10**e) + 4}" text-anchor="end">1e{e}</text>')
    out.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="none" stroke="#111"/>')
    out.append(f'<text x="{(L + W - R) / 2}" y="{H - 18}" text-anchor="middle">{xlabel}</text>')
    out.append(f'<text transform="translate(20,{(T + H - B) / 2}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    for i, (name, s) in enumerate(series.items()):
        s = [p for p in s if p[0] > 0 and p[1] > 0]
        if not s:
            continue
        c = colors[i % len(colors)]
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="'
                   + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in s) + '"/>')
        out += [f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="3.5" fill="{c}"/>' for a, b in s]
        ly = T + 16 + i * 20
        out.append(f'<line x1="{W - R + 12}" y1="{ly}" x2="{W - R + 34}" y2="{ly}" stroke="{c}" stroke-width="2"/>')
        out.append(f'<text x="{W - R + 40}" y="{ly + 4}">{name}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out))
    print(f"wrote {rel(path)}")


def fmt(v, digits=3):
    return "n/a" if v is None or (isinstance(v, (int, float)) and v < 0) else f"{v:.{digits}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("experiments", nargs="*", help="e2, e3 and/or e4")
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--out", type=Path, default=REPO / "results")
    ap.add_argument("--quick", action="store_true", help="small sizes for a smoke run (not PoC numbers)")
    ap.add_argument("--summarize", action="store_true", help="rebuild the summary from the latest CSVs")
    args = ap.parse_args()
    if args.summarize:
        return summarize_from_csv(args.out)
    if not args.experiments or any(e not in ("e2", "e3", "e4") for e in args.experiments):
        ap.error("name experiments from e2, e3, e4, or pass --summarize")

    bench = find_bench(args.bin_dir)
    env = capture_env.capture()
    if env.get("dirty"):
        print("warning: working tree has uncommitted changes; the logged commit does not fully describe the code")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    results: dict[str, list[dict]] = {}

    if "e2" in args.experiments:
        rows = []
        size = ["--res", "64", "--spp", "64"] if args.quick else ["--res", "256", "--spp", "1024"]
        for scene in ("s1_cornell", "s2_mirror_glass"):
            rows += run_bench(bench, ["parity", "--scene", scene, *size, "--debug-paths", "256",
                                      "--diff-dir", str(args.out / "e2" / "raw")])
        results["e2"] = rows
        write_csv(args.out / "e2", "e2", rows, env, stamp)

    if "e3" in args.experiments:
        size = ["--res", "128", "--spp", "16"] if args.quick else ["--res", "512", "--spp", "64"]
        rows = run_bench(bench, ["throughput", "--scene", "s2_mirror_glass", *size, "--repeats", "3"])
        results["e3"] = rows
        write_csv(args.out / "e3", "e3", rows, env, stamp)

    if "e4" in args.experiments:
        counts = "1000,10000" if args.quick else "1000,10000,100000,1000000"
        n_rays = "20000" if args.quick else "100000"
        rows = run_bench(bench, ["bvh", "--counts", counts, "--rays", n_rays, "--brute-max", "100000"])
        results["e4"] = rows
        write_csv(args.out / "e4", "e4", rows, env, stamp)
        series = {
            "host brute force": [(r["triangles"], r["host_brute_ns_per_ray"]) for r in rows],
            "host BVH": [(r["triangles"], r["host_bvh_ns_per_ray"]) for r in rows],
            "GPU brute force": [(r["triangles"], r["gpu_brute_ns_per_ray"]) for r in rows],
            "GPU BVH": [(r["triangles"], r["gpu_bvh_ns_per_ray"]) for r in rows],
        }
        svg_loglog(args.out / "e4" / "time_per_ray.svg", "PoC E4: time per ray vs triangle count (S3)",
                   "triangles", "ns per ray", series)

    write_summary(args.out / "poc_e2_e4_summary.md", results, env, stamp, args.quick)
    return 0


def write_summary(path: Path, results: dict, env: dict, stamp: str, quick: bool) -> None:
    lines = ["# PoC E2-E4 results (harness output)", "",
             f"Run {stamp} at commit `{env['commit'][:12]}`{' (dirty tree)' if env.get('dirty') else ''} on "
             f"{env['gpu']} (driver {env['driver']}, CUDA {env['cuda_toolkit']}), {env['cpu']}.", ""]
    if quick:
        lines += ["**Quick smoke run: sizes are reduced, these are not PoC numbers.**", ""]
    if "4070 Ti SUPER" not in str(env["gpu"]):
        lines += ["Not the PDD target GPU (RTX 4070 Ti SUPER): development numbers only. Re-run on the target "
                  "machine before entering values in the results log (#21).", ""]
    if "e2" in results:
        lines += ["## E2: CPU vs GPU parity (H2)", "",
                  "| Scene | Size | MAE (% of mean) | Threshold | Result | Sampled paths diverging |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for r in results["e2"]:
            thr = 1.0 if r["scene"] == "s1_cornell" else 2.0
            ok = r["mae_pct"] < thr
            lines.append(f"| {r['scene']} | {r['width']}x{r['height']}, {r['spp']} spp | {r['mae_pct']:.4f}% | "
                         f"< {thr:.0f}% | {'PASS' if ok else 'FAIL'} | "
                         f"{r['debug_paths_diverged']} / {r['debug_paths']} |")
        lines += ["", "CPU side: serial host renderer (bit-identical to the multithreaded CPU back end, tested in `cpu.*`, #10).", ""]
    if "e3" in results:
        rows = {r["backend"]: r for r in results["e3"]}
        gpu, cpu1 = rows.get("gpu"), rows.get("cpu_1_thread")
        cpu_all = rows.get("cpu_all_threads")
        lines += ["## E3: throughput and speedup (H3)", "",
                  "| Back end | Median ms (min-max) | Mrays/s |", "| --- | --- | --- |"]
        for name in ("gpu", "cpu_all_threads", "cpu_1_thread"):
            r = rows.get(name, {})
            if "ms_median" in r:
                lines.append(f"| {name} | {r['ms_median']:.1f} ({r['ms_min']:.1f}-{r['ms_max']:.1f}) | {r['mrays_per_s']:.1f} |")
            else:
                lines.append(f"| {name} | not measured | not measured |")
        if gpu and cpu_all:
            sp = cpu_all["ms_median"] / gpu["ms_median"]
            lines += ["", f"GPU speedup over the multithreaded CPU back end (all threads, not hand-vectorized, PDD D2): "
                      f"**{sp:.1f}x** (H3 target >= 10x: {'PASS' if sp >= 10 else 'FAIL'})."]
        if gpu and cpu1:
            lines += [f"GPU speedup over one CPU thread: {cpu1['ms_median'] / gpu['ms_median']:.1f}x."]
        if gpu:
            lines += [f"GPU throughput {gpu['mrays_per_s']:.0f} Mrays/s vs the 50 Mrays/s lever threshold: "
                      f"{'above' if gpu['mrays_per_s'] >= 50 else 'BELOW'}.", ""]
    if "e4" in results:
        lines += ["## E4: BVH scaling (H4)", "",
                  "| Triangles | Build ms | BVH MB | Host BVH ns/ray | Host brute ns/ray | Speedup | Hits identical | GPU BVH ns/ray |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in results["e4"]:
            same = "n/a (brute skipped)" if r["mismatches_bvh_vs_brute"] < 0 else (
                "yes (100%)" if r["mismatches_bvh_vs_brute"] == 0 else f"NO ({r['mismatches_bvh_vs_brute']} differ)")
            lines.append(f"| {r['triangles']:,} | {r['build_ms']:.1f} | {r['bvh_bytes'] / 1e6:.2f} | "
                         f"{r['host_bvh_ns_per_ray']:.0f} | {fmt(r['host_brute_ns_per_ray'], 0)} | "
                         f"{fmt(r['host_speedup'], 1)}{'x' if r['host_speedup'] > 0 else ''} | {same} | "
                         f"{r['gpu_bvh_ns_per_ray']:.2f} |")
        at100k = [r for r in results["e4"] if r["triangles"] == 100000]
        if at100k:
            r = at100k[0]
            ok = r["mismatches_bvh_vs_brute"] == 0 and r["host_speedup"] >= 50
            lines += ["", f"H4 at 100k triangles: speedup {r['host_speedup']:.0f}x (target >= 50x), hits identical: "
                      f"{r['mismatches_bvh_vs_brute'] == 0} -> **{'PASS' if ok else 'FAIL'}**.", ""]
        lines += ["![time per ray](e4/time_per_ray.svg)", ""]
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {rel(path)}")


def _number(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"True": True, "False": False}.get(v, v)


def summarize_from_csv(out: Path) -> int:
    results, env, stamp = {}, None, None
    for name in ("e2", "e3", "e4"):
        path = out / name / "latest.csv"
        if not path.exists():
            continue
        with path.open() as f:
            rows = [{k: _number(v) for k, v in r.items() if v != ""} for r in csv.DictReader(f)]
        results[name] = rows
        env = env or {k: rows[0].get(k) for k in ENV_FIELDS}
        stamp = stamp or rows[0]["date"]
    if not results:
        raise SystemExit(f"no latest.csv under {out}")
    env["commit"] = str(env["commit"])
    write_summary(out / "poc_e2_e4_summary.md", results, env, str(stamp), quick=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
