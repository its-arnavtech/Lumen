#!/usr/bin/env python3
"""Run the RQ1/RQ2 benchmark sweep and log it under results/bench/ (FR-13, NFR-6).

    python tools/run_sweep.py                                   # configs/bench/sweep_default.json
    python tools/run_sweep.py --config configs/bench/sweep_quick.json --out <dir>

Calls `lumen_bench sweep` with the grid from the config, adds the environment
block (commit, GPU, driver, CUDA, CPU, OS) to every row, and writes
results/bench/sweep_<timestamp>_<sha>.csv plus latest.csv and a short summary
(sweep_summary.md) with the GPU-over-host speedup per cell (RQ1) and time per
path against triangle count (RQ2). The charts for the report come from these
CSVs (#37).

Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_env  # noqa: E402
import run_poc  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def sweep_args(cfg: dict) -> list[str]:
    def joined(key):
        return ",".join(str(v) for v in cfg[key])

    return ["sweep", "--backends", joined("backends"), "--scenes", joined("scenes"), "--triangles", joined("triangles"),
            "--res", joined("resolution"), "--spp", joined("spp"), "--repeats", str(cfg.get("repeats", 3)),
            "--host-repeats", str(cfg.get("host_repeats", 1)), "--host-max-paths", str(cfg.get("host_max_paths", 1 << 20))]


def label(r: dict) -> str:
    return f"{r['scene']} ({r['triangles']:,} tris)" if r["scene"] == "s3_triangles" else r["scene"]


def summary(rows: list[dict], env: dict, stamp: str) -> str:
    lines = ["# Benchmark sweep (harness output)", "",
             f"Run {stamp} at commit `{env['commit'][:12]}`{' (dirty tree)' if env.get('dirty') else ''} on "
             f"{env['gpu']} (driver {env['driver']}, CUDA {env['cuda_toolkit']}), {env['cpu']}.", ""]
    if "4070 Ti SUPER" not in str(env["gpu"]):
        lines += ["Not the PDD target GPU: development numbers only; re-run on the RTX 4070 Ti SUPER for the report.", ""]
    done = [r for r in rows if not r["skipped"]]
    gpu = {(label(r), r["resolution"], r["spp"]): r for r in done if r["backend"] == "gpu"}
    host = {(label(r), r["resolution"], r["spp"]): r for r in done if r["backend"] == "host"}

    lines += ["## RQ1: GPU speedup over the host renderer (one CPU thread)", "",
              "Cells where both ran. The all-thread CPU back end (#10) replaces the host column when it lands.", "",
              "| Scene | Resolution | spp | Host Mrays/s | GPU Mrays/s | Speedup |", "| --- | --- | --- | --- | --- | --- |"]
    speedups = []
    for key in sorted(host, key=lambda k: (k[0], k[1], k[2])):
        if key in gpu:
            h, g = host[key], gpu[key]
            sp = h["ms_median"] / g["ms_median"]
            speedups.append(sp)
            lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {h['mrays_per_s']:.1f} | {g['mrays_per_s']:.0f} | {sp:.0f}x |")
    if speedups:
        lines += ["", f"Median speedup over one thread: {statistics.median(speedups):.0f}x across {len(speedups)} cells. "
                  "Small cells (1 spp at 128x128) understate the GPU: launch overhead dominates.", ""]

    lines += ["## RQ2: cost per path against triangle count (S3, largest cell per back end)", "",
              "| Triangles | Back end | Resolution x spp | Mrays/s | ns per path |", "| --- | --- | --- | --- | --- |"]
    s3 = [r for r in done if r["scene"] == "s3_triangles"]
    for backend in ("gpu", "host"):
        for tris in sorted({r["triangles"] for r in s3}):
            cells = [r for r in s3 if r["backend"] == backend and r["triangles"] == tris]
            if not cells:
                continue
            r = max(cells, key=lambda c: c["paths"])
            ns = r["ms_median"] * 1e6 / r["paths"]
            lines.append(f"| {tris:,} | {backend} | {r['resolution']}^2 x {r['spp']} | {r['mrays_per_s']:.1f} | {ns:.1f} |")
    skipped = sum(r["skipped"] for r in rows)
    lines += ["", f"{len(rows)} cells, {skipped} skipped (host cells above host_max_paths).", ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "bench" / "sweep_default.json")
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "bench")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    bench = run_poc.find_bench(args.bin_dir)
    env = capture_env.capture()
    if env.get("dirty"):
        print("warning: working tree has uncommitted changes; the logged commit does not fully describe the code")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = run_poc.run_bench(bench, sweep_args(cfg))
    for r in rows:
        r["config"] = args.config.name
    run_poc.write_csv(args.out, "sweep", rows, env, stamp)
    path = args.out / "sweep_summary.md"
    path.write_text(summary(rows, env, stamp))
    print(f"wrote {run_poc.rel(path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
