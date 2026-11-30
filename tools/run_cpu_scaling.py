#!/usr/bin/env python3
"""CPU back end thread scaling (#10): render one scene with 1, 2, 4, ... threads.

    python tools/run_cpu_scaling.py                          # demo scene, 256x256, 16 spp
    python tools/run_cpu_scaling.py --scene s2_mirror_glass --res 512 --spp 64 --repeats 3

Every row is the median of --repeats renders (timing excludes file I/O). The
CSV carries the commit hash and environment block (NFR-6) and goes to
results/cpu/scaling_<timestamp>_<sha>.csv plus results/cpu/latest.csv;
results/cpu/scaling.md is the readable table.

The CPU back end is multithreaded and optimized but not hand-vectorized (PDD
D2 note): scaling here is thread-level only. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_env  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ENV_FIELDS = ["commit", "dirty", "gpu", "driver", "cuda_toolkit", "cpu", "logical_cores", "os"]


def find_render(bin_dir: Path) -> Path:
    for cand in (bin_dir / "lumen_render.exe", bin_dir / "lumen_render"):
        if cand.exists():
            return cand
    raise SystemExit(f"lumen_render not found in {bin_dir}; build first (cmake --build build)")


def render_once(exe: Path, scene: str, backend: str, threads: int | None, res: int, spp: int) -> dict:
    cmd = [str(exe), "--scene", scene, "--backend", backend, "--res", str(res), "--spp", str(spp), "--json"]
    if threads:
        cmd += ["--threads", str(threads)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{proc.stdout}\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def thread_counts(cores: int) -> list[int]:
    counts, t = [], 1
    while t < cores:
        counts.append(t)
        t *= 2
    counts.append(cores)
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", default="demo")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, nargs="*", help="thread counts (default: powers of two up to the core count)")
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "cpu")
    args = ap.parse_args()

    exe = find_render(args.bin_dir)
    env = capture_env.capture()
    cores = int(env.get("logical_cores") or os.cpu_count() or 1)
    counts = args.threads or thread_counts(cores)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")

    render_once(exe, args.scene, "cpu", counts[0], min(args.res, 64), 1)  # warm-up (page in the binary)
    host = [render_once(exe, args.scene, "host", None, args.res, args.spp) for _ in range(args.repeats)]
    host_ms = statistics.median(r["ms"] for r in host)
    rows = [{"scene": args.scene, "backend": "host", "threads": 1, "width": args.res, "height": args.res,
             "spp": args.spp, "repeats": args.repeats, "ms_median": round(host_ms, 3),
             "ms_min": min(r["ms"] for r in host), "ms_max": max(r["ms"] for r in host),
             "rays": host[0]["rays"], "mrays_per_s": round(host[0]["rays"] / (host_ms * 1e3), 3),
             "speedup_vs_1_thread": None, "efficiency": None}]
    base = None
    for t in counts:
        runs = [render_once(exe, args.scene, "cpu", t, args.res, args.spp) for _ in range(args.repeats)]
        ms = statistics.median(r["ms"] for r in runs)
        base = base or ms
        rows.append({"scene": args.scene, "backend": "cpu", "threads": t, "width": args.res, "height": args.res,
                     "spp": args.spp, "repeats": args.repeats, "ms_median": round(ms, 3),
                     "ms_min": min(r["ms"] for r in runs), "ms_max": max(r["ms"] for r in runs),
                     "rays": runs[0]["rays"], "mrays_per_s": round(runs[0]["rays"] / (ms * 1e3), 3),
                     "speedup_vs_1_thread": round(base / ms, 3), "efficiency": round(base / ms / t, 3)})
        print(f"cpu x{t}: {ms:.1f} ms, {rows[-1]['mrays_per_s']:.1f} Mrays/s, speedup {base / ms:.2f}x")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"scaling_{stamp}_{env['commit'][:8]}.csv"
    fields = ["date"] + list(rows[0]) + ENV_FIELDS
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({"date": stamp, **r, **{k: env.get(k) for k in ENV_FIELDS}})
    shutil.copyfile(path, args.out / "latest.csv")

    lines = [f"# CPU back end thread scaling", "",
             f"{args.scene}, {args.res}x{args.res}, {args.spp} spp, median of {args.repeats}. Run {stamp} at commit "
             f"`{env['commit'][:12]}`{' (dirty tree)' if env.get('dirty') else ''} on {env['cpu']} "
             f"({cores} logical cores), {env['os']}.", "",
             "| Back end | Threads | Median ms (min-max) | Mrays/s | Speedup vs 1 thread | Efficiency |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        sp = "-" if r["speedup_vs_1_thread"] is None else f"{r['speedup_vs_1_thread']:.2f}x"
        ef = "-" if r["efficiency"] is None else f"{100 * r['efficiency']:.0f}%"
        lines.append(f"| {r['backend']} | {r['threads']} | {r['ms_median']:.1f} ({r['ms_min']:.1f}-{r['ms_max']:.1f}) | "
                     f"{r['mrays_per_s']:.1f} | {sp} | {ef} |")
    lines += ["", "`host` is the serial reference renderer; `cpu` is the multithreaded back end. Both produce "
              "bit-identical images. Not hand-vectorized (PDD D2): scaling is thread-level only.", ""]
    (args.out / "scaling.md").write_text("\n".join(lines))
    print(f"wrote {path.relative_to(REPO)} and results/cpu/scaling.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
