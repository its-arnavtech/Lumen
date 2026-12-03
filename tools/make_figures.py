#!/usr/bin/env python3
"""Regenerate the RQ1-RQ4 charts and tables from the CSVs under results/ (issue #37, PDD RQ1-RQ4, NFR-6).

    python tools/make_figures.py                  # reads results/, writes results/figures/
    python tools/make_figures.py --results R --out O

One command, no timestamps in the output: unchanged CSVs give byte-identical figures, so a diff of results/figures/
shows only real changes. Every figure footer names its source CSV, run, commit, GPU and driver, and says when the
GPU is not the PDD target (RTX 4070 Ti SUPER). Nothing is estimated: a quantity that was not measured is left out
and listed under "Not measured yet" in results/figures/README.md.

  RQ1  GPU vs CPU    results/bench/latest.csv (sweep, speedup over one CPU thread vs resolution),
                     results/e3/latest.csv (headline at 512x512, 64 spp, M3: >= 10x)
  RQ2  BVH           results/e4/latest.csv (time per ray, speedup over brute force, M4: >= 50x at 100k triangles),
                     results/bench/latest.csv (full-render throughput vs triangle count)
  RQ3  quality       not drawn here: tools/evaluate.py draws the quality table and charts (results/eval/<run>/);
                     the README links them and the ablations
  RQ4  effective     results/e7/{psnr,h6}_latest.csv, only when they hold a result that is valid for the target GPU
       speedup       (tools/run_e7.py with a denoiser)

Standard library only (tools/svgplot.py draws the SVGs).
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svgplot  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TARGET_GPU = "RTX 4070 Ti SUPER"
M3_TARGET, M4_TARGET = 10.0, 50.0
RES_TICKS = [(128, "128"), (256, "256"), (512, "512"), (1024, "1024")]
TRI_TICKS = [(1e3, "1K"), (1e4, "10K"), (1e5, "100K"), (1e6, "1M")]


# ----------------------------------------------------------------------------- reading
def read_csv(path: Path) -> list[dict] | None:
    if not path.is_file():
        return None
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def num(v: str | None) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def provenance(rows: list[dict], source: str) -> str:
    """Source CSV, run, commit, GPU and driver of the rows a figure draws on (NFR-6)."""
    runs = sorted({r.get("date", "") for r in rows})
    commits = sorted({(r.get("commit") or "")[:8] for r in rows})
    gpus = sorted({r.get("gpu", "") for r in rows})
    drivers = sorted({r.get("driver", "") for r in rows})
    cuda = sorted({r.get("cuda_toolkit", "") for r in rows})
    gpu = ", ".join(g for g in gpus if g)
    text = f"Data: {source}, run {', '.join(runs)}, commit {', '.join(commits)}. GPU: {gpu}"
    if any(drivers):
        text += f", driver {', '.join(d for d in drivers if d)}"
    if any(cuda):
        text += f", CUDA {', '.join(c for c in cuda if c)}"
    text += "."
    if gpu and TARGET_GPU not in gpu:
        text += f" Development GPU, not the PDD target ({TARGET_GPU}): not final numbers."
    return text


# ----------------------------------------------------------------------------- RQ1
def sweep_cells(rows: list[dict]) -> dict[tuple, dict[str, float]]:
    """(scene, triangles, resolution, spp) -> {backend: Mrays/s}, measured cells only (skipped cells have no number)."""
    cells: dict[tuple, dict[str, float]] = {}
    for r in rows:
        if r.get("skipped") == "True" or num(r.get("mrays_per_s")) in (None, 0.0):
            continue
        key = (r["scene"], int(r["triangles"]), int(r["resolution"]), int(r["spp"]))
        cells.setdefault(key, {})[r["backend"]] = float(r["mrays_per_s"])
    return cells


RQ1_SCENES = [("s1_cornell", 10, "S1 Cornell box", 1), ("s2_mirror_glass", 0, "S2 mirror and glass", 2),
              ("s3_triangles", 1000, "S3, 1,000 triangles", 3)]


def rq1_series(rows: list[dict], spp: int = 1) -> list[dict]:
    cells = sweep_cells(rows)
    out = []
    for scene, tris, label, slot in RQ1_SCENES:
        pts = []
        for res, _ in RES_TICKS:
            c = cells.get((scene, tris, int(res), spp), {})
            if "gpu" in c and "host" in c:
                pts.append((float(res), c["gpu"] / c["host"]))
        if pts:
            out.append({"name": label, "slot": slot, "points": pts, "unit": "x", "xname": "resolution"})
    return out


def draw_rq1(out: Path, bench: list[dict], source: str) -> list[Path]:
    series = rq1_series(bench)
    if not series:
        return []
    top = max(y for s in series for _, y in s["points"])
    ymax = 50 * math.ceil(top * 1.12 / 50)
    f = out / "rq1_speedup_vs_resolution.svg"
    svgplot.line_chart(
        f, "RQ1: GPU speedup over one CPU thread, by image size",
        "Throughput (Mrays/s) of the CUDA back end divided by the single-thread CPU renderer, 1 spp, same scene on both.",
        series, xlabel="image size (pixels per side)", ylabel="GPU speedup over one CPU thread (x)",
        xticks=[(float(r), label) for r, label in RES_TICKS], yticks=[(float(v), f"{v}x") for v in range(0, int(ymax) + 1, 50)],
        xlog=True, ylim=(0, ymax), refs=[{"y": M3_TARGET, "label": f"M3 target: {M3_TARGET:.0f}x"}],
        footer=provenance(bench, source) + " Host column is one CPU thread; the all-thread CPU back end is not measured here.",
        desc="Line chart, one line per scene, GPU speedup against image size from 128 to 1024 pixels.")
    return [f]


def draw_rq1_headline(out: Path, e3: list[dict], source: str) -> list[Path]:
    gpu = next((r for r in e3 if r["backend"] == "gpu" and num(r["ms_median"])), None)
    cpu1 = next((r for r in e3 if r["backend"] == "cpu_1_thread" and num(r["ms_median"])), None)
    if not (gpu and cpu1):
        return []
    sp = float(gpu["mrays_per_s"]) / float(cpu1["mrays_per_s"])
    f = out / "rq1_headline.svg"
    svgplot.stat_tile(
        f, "GPU vs one CPU thread (E3)", f"{sp:,.0f}x",
        [f"{gpu['scene']}, {gpu['width']}x{gpu['height']}, {gpu['spp']} spp, median of {gpu['repeats']}",
         f"GPU {float(gpu['mrays_per_s']):,.0f} Mrays/s ({float(gpu['ms_median']):.1f} ms) vs CPU {float(cpu1['mrays_per_s']):.1f} Mrays/s "
         f"({float(cpu1['ms_median']):,.0f} ms)"],
        target=f"M3 target: at least {M3_TARGET:.0f}x - {'met' if sp >= M3_TARGET else 'NOT met'}", footer=provenance(e3, source))
    return [f]


# ----------------------------------------------------------------------------- RQ2
def e4_points(rows: list[dict], key: str) -> list[tuple[float, float]]:
    pts = []
    for r in rows:
        v = num(r.get(key))
        if v is not None and v > 0:  # -1 marks a run that was not made (brute force at 1M triangles)
            pts.append((float(r["triangles"]), v))
    return pts


def draw_rq2_time_per_ray(out: Path, e4: list[dict], source: str) -> list[Path]:
    spec = [("CPU brute force", "host_brute_ns_per_ray", 1, "square", True), ("CPU + BVH", "host_bvh_ns_per_ray", 1, "circle", False),
            ("GPU brute force", "gpu_brute_ns_per_ray", 2, "square", True), ("GPU + BVH", "gpu_bvh_ns_per_ray", 2, "circle", False)]
    series = [{"name": n, "slot": slot, "shape": shape, "hollow": hollow, "points": e4_points(e4, k), "unit": " ns",
               "xname": "triangles"} for n, k, slot, shape, hollow in spec]
    series = [s for s in series if s["points"]]
    if not series:
        return []
    f = out / "rq2_time_per_ray.svg"
    svgplot.line_chart(
        f, "RQ2: time per ray vs scene size, BVH and brute force",
        "Closest-hit query time per ray on random triangles (E4); hollow squares are brute force, filled circles the BVH. "
        "Brute force was not run at 1M triangles.",
        series, xlabel="triangles in the scene", ylabel="time per ray (ns, log scale)", xticks=TRI_TICKS,
        yticks=[(10.0 ** e, label) for e, label in zip(range(0, 8), ["1", "10", "100", "1K", "10K", "100K", "1M", "10M"])],
        xlog=True, ylog=True, footer=provenance(e4, source))
    return [f]


def bvh_speedups(e4: list[dict]) -> dict[str, list[tuple[float, float]]]:
    out = {"CPU": [], "GPU": []}
    for r in e4:
        t = float(r["triangles"])
        hb, hr = num(r.get("host_bvh_ns_per_ray")), num(r.get("host_brute_ns_per_ray"))
        gb, gr = num(r.get("gpu_bvh_ns_per_ray")), num(r.get("gpu_brute_ns_per_ray"))
        if hb and hr and hb > 0 and hr > 0:
            out["CPU"].append((t, hr / hb))
        if gb and gr and gb > 0 and gr > 0:
            out["GPU"].append((t, gr / gb))
    return out


def draw_rq2_speedup(out: Path, e4: list[dict], source: str) -> list[Path]:
    sp = bvh_speedups(e4)
    series = [{"name": f"{n} BVH speedup", "slot": slot, "points": sp[n], "unit": "x", "xname": "triangles"}
              for n, slot in (("CPU", 1), ("GPU", 2)) if sp[n]]
    if not series:
        return []
    f = out / "rq2_bvh_speedup.svg"
    svgplot.line_chart(
        f, "RQ2: how much the BVH helps as the scene grows",
        "Brute-force time per ray divided by BVH time per ray, same rays, same back end.",
        series, xlabel="triangles in the scene", ylabel="BVH speedup over brute force (x, log scale)",
        xticks=[t for t in TRI_TICKS if t[0] <= max(x for s in series for x, _ in s["points"])],
        yticks=[(1.0, "1x"), (10.0, "10x"), (100.0, "100x"), (1000.0, "1000x")], xlog=True, ylog=True,
        refs=[{"y": M4_TARGET, "label": f"M4 target: {M4_TARGET:.0f}x at 100K triangles"}], footer=provenance(e4, source))
    return [f]


def throughput_series(rows: list[dict], res: int = 512, spp: int = 1) -> list[dict]:
    cells = sweep_cells(rows)
    out = []
    for backend, label, slot in (("gpu", "GPU", 2), ("host", "one CPU thread", 1)):
        pts = [(float(t), c[backend]) for (scene, t, r, s), c in cells.items()
               if scene == "s3_triangles" and r == res and s == spp and backend in c]
        if pts:
            out.append({"name": label, "slot": slot, "points": sorted(pts), "unit": " Mrays/s", "xname": "triangles"})
    return out


def draw_rq2_throughput(out: Path, bench: list[dict], source: str) -> list[Path]:
    series = throughput_series(bench)
    if not series:
        return []
    f = out / "rq2_render_throughput.svg"
    svgplot.line_chart(
        f, "RQ2: full-render throughput vs scene size (BVH on)",
        "S3 random triangles, 512x512, 1 spp: whole path tracer, not just the closest-hit query.",
        series, xlabel="triangles in the scene", ylabel="throughput (Mrays/s, log scale)", xticks=TRI_TICKS,
        yticks=[(0.1, "0.1"), (1.0, "1"), (10.0, "10"), (100.0, "100"), (1000.0, "1000")], xlog=True, ylog=True,
        footer=provenance(bench, source))
    return [f]


# ----------------------------------------------------------------------------- RQ4
def draw_rq4(out: Path, psnr: list[dict] | None, h6: list[dict] | None, source: str) -> tuple[list[Path], str | None]:
    """Only a result that is valid for the target GPU is drawn; otherwise returns the reason it was left out."""
    if not psnr or not h6:
        return [], "no results/e7 yet (run tools/run_e7.py on the GPU machine, then with a denoiser)"
    r = h6[0]
    if r.get("denoiser") in (None, "", "skipped"):
        return [], "results/e7 has the quality ladder but no denoiser (H6 not evaluated yet)"
    if r.get("h6_valid") != "True":
        return [], "results/e7 is not valid for H6 (renders or denoiser timing not from the target GPU)"
    spp = [(float(p["spp"]), float(p[r["metric"]])) for p in psnr]
    den = float(r["denoised_psnr"])
    sp = float(r["effective_speedup"])
    n = f"> {int(max(s for s, _ in spp))}" if r["n_is_lower_bound"] == "True" else r["n_discrete"]
    f = out / "rq4_effective_speedup.svg"
    series = [{"name": "plain render", "slot": 1, "points": spp, "unit": " dB", "xname": "spp"},
              {"name": f"denoised 1 spp ({r['denoiser']})", "slot": 2, "points": [(spp[0][0], den), (spp[-1][0], den)],
               "unit": " dB", "xname": "spp", "end_label": False}]
    lo, hi = 5 * math.floor(min(y for _, y in spp + [(0, den)]) / 5), 5 * math.ceil(max(y for _, y in spp + [(0, den)]) / 5)
    svgplot.line_chart(
        f, "RQ4: effective speedup of denoising 1 spp",
        f"A plain render needs N = {n} spp to match the denoised 1-spp PSNR. Effective speedup {sp:.2f}x "
        f"(t(denoise) {float(r['denoise_ms']):.1f} ms, t(1 spp) {float(r['t1spp_ms_median']):.2f} ms).",
        series, xlabel="samples per pixel (plain render)", ylabel=f"PSNR vs reference (dB, {r['metric'].split('_')[1]})",
        xticks=[(s, f"{int(s)}") for s, _ in spp], yticks=[(float(v), str(v)) for v in range(int(lo), int(hi) + 1, 5)],
        xlog=True, ylim=(lo, hi), footer=provenance(h6, source))
    return [f], None


# ----------------------------------------------------------------------------- tables
def md_table(head: list[str], body: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"] + ["| " + " | ".join(r) + " |" for r in body]


def write_readme(out: Path, figs: list[Path], bench, e3, e4, rq4_reason: str | None, e7) -> None:
    L = ["# Figures and tables (RQ1-RQ4)", "",
         "Generated by `python tools/make_figures.py` from the CSVs under `results/`; do not edit by hand. Each SVG footer names its "
         "source run, commit and GPU (NFR-6).", ""]
    names = {f.name for f in figs}
    if bench and "rq1_speedup_vs_resolution.svg" in names:
        L += ["## RQ1: GPU vs CPU", ""]
        if "rq1_headline.svg" in names:
            L += ["![headline](rq1_headline.svg)", ""]
        L += ["![speedup by size](rq1_speedup_vs_resolution.svg)", "", "Speedup over one CPU thread, 1 spp (GPU Mrays/s / CPU Mrays/s):", ""]
        series = rq1_series(bench)
        L += md_table(["Scene"] + [str(r) for r, _ in RES_TICKS],
                      [[s["name"]] + [f"{dict(s['points']).get(float(r)):.0f}x" if float(r) in dict(s["points"]) else "n/a"
                                      for r, _ in RES_TICKS] for s in series])
        L.append("")
    if e3:
        gpu = next((r for r in e3 if r["backend"] == "gpu" and num(r["ms_median"])), None)
        if gpu:
            L += [f"E3 ({gpu['scene']}, {gpu['width']}x{gpu['height']}, {gpu['spp']} spp):", ""]
            L += md_table(["Back end", "Median ms", "Mrays/s", "vs one CPU thread"],
                          [[r["backend"], f"{float(r['ms_median']):,.1f}", f"{float(r['mrays_per_s']):,.1f}",
                            f"{float(r['mrays_per_s']) / float(next(x for x in e3 if x['backend'] == 'cpu_1_thread')['mrays_per_s']):,.1f}x"]
                           for r in e3 if num(r["ms_median"])])
            L.append("")
    if e4 and "rq2_time_per_ray.svg" in names:
        L += ["## RQ2: BVH", "", "![time per ray](rq2_time_per_ray.svg)", "", "![BVH speedup](rq2_bvh_speedup.svg)", ""]
        sp = bvh_speedups(e4)
        rows = []
        for r in e4:
            t = float(r["triangles"])
            def cell(v):
                return f"{v:,.1f}" if v is not None and v > 0 else "not run"
            rows.append([f"{int(t):,}", cell(num(r["host_bvh_ns_per_ray"])), cell(num(r["host_brute_ns_per_ray"])),
                         cell(num(r["gpu_bvh_ns_per_ray"])), cell(num(r["gpu_brute_ns_per_ray"])),
                         f"{dict(sp['CPU']).get(t, float('nan')):,.0f}x" if t in dict(sp["CPU"]) else "n/a",
                         f"{dict(sp['GPU']).get(t, float('nan')):,.0f}x" if t in dict(sp["GPU"]) else "n/a"])
        L += md_table(["Triangles", "CPU BVH ns/ray", "CPU brute ns/ray", "GPU BVH ns/ray", "GPU brute ns/ray",
                       "CPU BVH speedup", "GPU BVH speedup"], rows)
        at100k = {k: dict(v).get(1e5) for k, v in sp.items()}
        if all(v is not None for v in at100k.values()):
            L += ["", f"M4 (BVH at least {M4_TARGET:.0f}x faster than brute force at 100K triangles): CPU {at100k['CPU']:.0f}x, "
                  f"GPU {at100k['GPU']:.0f}x - {'met' if min(at100k.values()) >= M4_TARGET else 'NOT met'} on both."]
        L.append("")
    if "rq2_render_throughput.svg" in names:
        L += ["![throughput](rq2_render_throughput.svg)", "", "Full-render throughput, S3 at 512x512, 1 spp (Mrays/s):", ""]
        ts = throughput_series(bench)
        tri = sorted({x for s in ts for x, _ in s["points"]})
        L += md_table(["Triangles"] + [s["name"] for s in ts],
                      [[f"{int(t):,}"] + [f"{dict(s['points']).get(t, float('nan')):,.1f}" if t in dict(s["points"]) else "n/a" for s in ts]
                       for t in tri])
        L.append("")
    if "rq4_effective_speedup.svg" in names:
        L += ["## RQ4: effective speedup", "", "![effective speedup](rq4_effective_speedup.svg)", ""]
    L += ["## RQ3: denoiser quality", "",
          "Drawn by `tools/evaluate.py` with the per-frame scores: the test-split table and charts are in "
          "[`results/eval/v1_lean_test/`](../eval/v1_lean_test/summary.md), the input and design ablations in "
          "[`results/ablations/`](../ablations/README.md).", ""]
    L += ["## Not measured yet", ""]
    if e3 and any(r["backend"] == "cpu_all_threads" and not num(r["ms_median"]) for r in e3):
        L.append("- RQ1, all-thread CPU back end at 512x512 (E3 row is a placeholder): needs a run on the GPU laptop. "
                 "`results/cpu/` has thread scaling from a different (2-core sandbox) machine, which is not mixed into these charts.")
    if rq4_reason:
        L.append("- RQ4 effective speedup: " + rq4_reason + ".")
    L.append("- All GPU numbers above are from the development laptop, not the PDD target GPU, and must be re-run there for the report.")
    (out / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--out", type=Path, default=None, help="default: <results>/figures")
    a = ap.parse_args()
    out = a.out or a.results / "figures"
    out.mkdir(parents=True, exist_ok=True)
    R = a.results
    bench, e3, e4 = read_csv(R / "bench" / "latest.csv"), read_csv(R / "e3" / "latest.csv"), read_csv(R / "e4" / "latest.csv")
    e7p, e7h = read_csv(R / "e7" / "psnr_latest.csv"), read_csv(R / "e7" / "h6_latest.csv")
    figs: list[Path] = []
    if bench:
        figs += draw_rq1(out, bench, "results/bench/latest.csv") + draw_rq2_throughput(out, bench, "results/bench/latest.csv")
    else:
        print("RQ1/RQ2 sweep charts: results/bench/latest.csv not found", file=sys.stderr)
    if e3:
        figs += draw_rq1_headline(out, e3, "results/e3/latest.csv")
    if e4:
        figs += draw_rq2_time_per_ray(out, e4, "results/e4/latest.csv") + draw_rq2_speedup(out, e4, "results/e4/latest.csv")
    else:
        print("RQ2 BVH charts: results/e4/latest.csv not found", file=sys.stderr)
    rq4, reason = draw_rq4(out, e7p, e7h, "results/e7/h6_latest.csv")
    figs += rq4
    write_readme(out, figs, bench, e3, e4, reason, e7h)
    for f in figs:
        print(f"wrote {f.relative_to(REPO) if f.is_relative_to(REPO) else f}")
    print(f"wrote {(out / 'README.md').relative_to(REPO) if out.is_relative_to(REPO) else out / 'README.md'}")
    print(f"RQ4: {reason or 'drawn'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
