#!/usr/bin/env python3
"""Generate a Lumen dataset from a config: renders + manifest.json (FR-8).

    python tools/make_dataset.py --config configs/datasets/poc_toy.json --out data/poc_toy
    python tools/make_dataset.py --config configs/datasets/poc_toy.json --dry-run --mrays 300
    python tools/make_dataset.py --config ... --out ... --shard 0/4       # one of 4 queue jobs
    python tools/make_dataset.py --config ... --out ... --verify 3        # regenerate 3 frames, compare bytes

The driver calls build/apps/lumen_dataset once per chunk of frames. It is
resumable: frames whose frame.json exists are skipped, so an interrupted run
(or an overnight queue job, PDD §7.5) continues where it stopped. The
manifest records everything needed to regenerate the data bit for bit: the
config, the seed rule, renderer settings and the commit.

Config (JSON):
    resolution, noisy_spp, seeds, ref_spp, aov_spp, base_seed, max_depth, rr_depth
    scenes: {name: {"frames": N, optional "path" (.json scene file), "triangles", "scene_seed"}}
    split:  {"train"|"val"|"test": [scene name | {"scene": name, "frames": [a, b]}]}

Standard library only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import filecmp
import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture_env  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1
RAYS_PER_PATH = 8  # PDD §7.2 planning assumption (depth 4 with a shadow ray per bounce)
CHUNK = 10         # frames per lumen_dataset call
FILES = ["albedo.exr", "normal.exr", "depth.exr", "ref.exr"]


def load_config(path: Path) -> dict:
    cfg = load_config_dict(json.loads(path.read_text()), str(path))
    cfg.setdefault("name", path.stem)
    return cfg


def load_config_dict(cfg: dict, path: str = "config") -> dict:
    for key in ("resolution", "noisy_spp", "seeds", "ref_spp", "scenes", "split"):
        if key not in cfg:
            raise SystemExit(f"{path}: missing '{key}'")
    cfg.setdefault("aov_spp", 16)
    cfg.setdefault("base_seed", 1000)
    cfg.setdefault("max_depth", 8)
    cfg.setdefault("rr_depth", 3)
    cfg.setdefault("name", "dataset")
    for split, entries in cfg["split"].items():
        for e in entries:
            name = e if isinstance(e, str) else e["scene"]
            if name not in cfg["scenes"]:
                raise SystemExit(f"{path}: split '{split}' uses unknown scene '{name}'")
    return cfg


def find_tool(bin_dir: Path, name: str) -> Path:
    for cand in (bin_dir / f"{name}.exe", bin_dir / name):
        if cand.exists():
            return cand
    raise SystemExit(f"{name} not found in {bin_dir}; build first (cmake --build build)")


def chunks(cfg: dict) -> list[tuple[str, int, int]]:
    """(scene, first, last) work items in a stable order."""
    out = []
    for name, sc in cfg["scenes"].items():
        n = int(sc["frames"])
        out += [(name, a, min(a + CHUNK, n)) for a in range(0, n, CHUNK)]
    return out


def tool_args(cfg: dict, scene: str, first: int, last: int, out: Path, backend: str) -> list[str]:
    sc = cfg["scenes"][scene]
    w, h = cfg["resolution"]
    args = ["--scene", sc.get("path", scene), "--name", scene, "--out", str(out), "--frames", f"{first}:{last}", "--total-frames", str(sc["frames"]),
            "--res", f"{w}x{h}", "--seeds", str(cfg["seeds"]), "--noisy-spp", str(cfg["noisy_spp"]),
            "--ref-spp", str(cfg["ref_spp"]), "--aov-spp", str(cfg["aov_spp"]), "--base-seed", str(cfg["base_seed"]),
            "--max-depth", str(cfg["max_depth"]), "--rr-depth", str(cfg["rr_depth"]), "--backend", backend]
    if "triangles" in sc:
        args += ["--triangles", str(sc["triangles"])]
    if "scene_seed" in sc:
        args += ["--scene-seed", str(sc["scene_seed"])]
    return args


def budget(cfg: dict, mrays: list[float]) -> str:
    w, h = cfg["resolution"]
    px = w * h
    frames = sum(int(s["frames"]) for s in cfg["scenes"].values())
    paths = px * (cfg["ref_spp"] + cfg["seeds"] * cfg["noisy_spp"])
    rays_frame = paths * RAYS_PER_PATH + px * cfg["aov_spp"]
    channels = 3 * cfg["seeds"] + 3 + 3 + 1 + 3
    gb = frames * px * channels * 2 / 1e9
    lines = [f"dataset '{cfg['name']}': {frames} frames at {w}x{h}, {cfg['seeds']} x {cfg['noisy_spp']} spp noisy, "
             f"{cfg['ref_spp']} spp reference",
             f"  rays per frame ~ {rays_frame / 1e9:.2f} G (assuming {RAYS_PER_PATH} rays per path)",
             f"  disk ~ {gb:.2f} GB ({channels} half-float channels per pixel, uncompressed)"]
    for m in mrays:
        sec = rays_frame / (m * 1e6)
        lines.append(f"  at {m:g} Mrays/s: {sec:.1f} s per frame, {sec * frames / 3600:.2f} GPU-h total")
    return "\n".join(lines)


def write_manifest(cfg: dict, out: Path, backend: str, config_path: Path) -> None:
    env = capture_env.capture()
    scenes_by_split = {}
    splits = {}
    for split, entries in cfg["split"].items():
        names, ranges = [], []
        for e in entries:
            name = e if isinstance(e, str) else e["scene"]
            frames = [0, int(cfg["scenes"][name]["frames"])] if isinstance(e, str) else list(e["frames"])
            if name not in names:
                names.append(name)
            ranges.append({"scene": name, "frames": frames})
        scenes_by_split[split] = names
        splits[split] = ranges
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "name": cfg["name"],
        "resolution": cfg["resolution"],
        "noisy_spp": cfg["noisy_spp"],
        "ref_spp": cfg["ref_spp"],
        "aov_spp": cfg["aov_spp"],
        "seeds": list(range(cfg["seeds"])),
        "scenes": scenes_by_split,
        "splits": splits,
        "frames": {name: int(s["frames"]) for name, s in cfg["scenes"].items()},
        "layout": "<scene>/<frame:04d>/{beauty_s<k>,albedo,normal,depth,ref}.exr + frame.json",
        "conventions": {"format": "OpenEXR, uncompressed HALF, linear", "normal": "camera space (x right, y up, "
                        "z towards the viewer), [-1, 1], channels R,G,B", "depth": "distance along the view axis, "
                        "scene units, channel Z", "albedo": "1.0 for mirror, glass, emitters and background",
                        "background": "normal 0, depth 0"},
        "seed_rule": {"base_seed": cfg["base_seed"], "rule": "seed = base_seed + 1024 * frame + stream",
                      "streams": {"noisy k": "k", "aov": 1022, "reference": 1023}},
        "renderer": {"backend": backend, "max_depth": cfg["max_depth"], "rr_depth": cfg["rr_depth"],
                     "estimator": "unidirectional path tracing, NEE + MIS (power heuristic), Russian roulette"},
        "config": {"path": str(config_path), "contents": cfg},
        "commit": env["commit"],
        "dirty": env["dirty"],
        "environment": {k: env.get(k) for k in ("gpu", "driver", "cuda_toolkit", "cpu", "os")},
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {out / 'manifest.json'}")


def run_chunks(tool: Path, cfg: dict, work: list, out: Path, backend: str, skip_existing: bool) -> tuple[int, float]:
    rendered, gpu_ms = 0, 0.0
    t0 = time.time()
    total = sum(b - a for _, a, b in work)
    done = 0
    for scene, a, b in work:
        args = tool_args(cfg, scene, a, b, out, backend) + (["--skip-existing"] if skip_existing else [])
        proc = subprocess.Popen([str(tool), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in proc.stdout:
            if not line.startswith("{"):
                continue
            rec = json.loads(line)
            done += 1
            if not rec.get("skipped"):
                rendered += 1
                gpu_ms += rec["render_ms"]
            el = time.time() - t0
            eta = el / done * (total - done)
            print(f"[{done}/{total}] {rec['scene']} frame {rec['frame']}"
                  + (" (skipped)" if rec.get("skipped") else f" {rec['render_ms'] / 1000:.1f} s GPU")
                  + f", elapsed {el / 60:.1f} min, eta {eta / 60:.1f} min", flush=True)
        if proc.wait() != 0:
            raise SystemExit(f"lumen_dataset failed: {proc.stderr.read()}")
    return rendered, gpu_ms


def verify(tool: Path, cfg: dict, out: Path, backend: str, count: int) -> bool:
    """Regenerates `count` random frames and compares every EXR byte for byte."""
    frames = [(s, f) for s, sc in cfg["scenes"].items() for f in range(int(sc["frames"]))]
    picks = random.Random(0).sample(frames, min(count, len(frames)))
    ok = True
    with tempfile.TemporaryDirectory(prefix="lumen_verify_") as tmp:
        for scene, f in picks:
            subprocess.run([str(tool), *tool_args(cfg, scene, f, f + 1, Path(tmp), backend)], check=True,
                           capture_output=True)
            a, b = out / scene / f"{f:04d}", Path(tmp) / scene / f"{f:04d}"
            names = FILES + [f"beauty_s{k}.exr" for k in range(cfg["seeds"])]
            same = all((a / n).exists() and filecmp.cmp(a / n, b / n, shallow=False) for n in names)
            print(f"verify {scene} frame {f}: {'identical' if same else 'DIFFERENT'}")
            ok &= same
    return ok


def report(cfg: dict, out: Path) -> dict:
    """Completion, GPU time and disk use, from the frame.json files on disk."""
    rep = {"name": cfg["name"], "scenes": {}, "frames_expected": 0, "frames_done": 0, "gpu_hours": 0.0,
           "wall_hours": 0.0, "bytes": 0}
    for scene, sc in cfg["scenes"].items():
        n = int(sc["frames"])
        done, ms, wall, size = 0, 0.0, 0.0, 0
        for f in range(n):
            d = out / scene / f"{f:04d}"
            marker = d / "frame.json"
            if marker.exists():
                info = json.loads(marker.read_text())
                done += 1
                ms += info.get("render_ms", 0.0)
                wall += info.get("wall_ms", 0.0)
            if d.exists():
                size += sum(p.stat().st_size for p in d.iterdir() if p.is_file())
        rep["scenes"][scene] = {"frames": n, "done": done, "gpu_hours": ms / 3.6e6, "bytes": size,
                                "mean_gpu_s_per_frame": ms / 1e3 / done if done else None}
        rep["frames_expected"] += n
        rep["frames_done"] += done
        rep["gpu_hours"] += ms / 3.6e6
        rep["wall_hours"] += wall / 3.6e6
        rep["bytes"] += size
    return rep


def write_checksums(out: Path) -> Path:
    """SHA256SUMS over every file in the dataset (sha256sum -c compatible)."""
    lines = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            h = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            lines.append(f"{h.hexdigest()}  {p.relative_to(out).as_posix()}")
    path = out / "SHA256SUMS"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--backend", default="gpu", choices=["gpu", "host"])
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--dry-run", action="store_true", help="print the ray, time and disk budget and exit")
    ap.add_argument("--mrays", type=float, nargs="*", default=[50, 150, 300],
                    help="throughputs for the budget (PDD §7.2 range; pass the measured E3 value)")
    ap.add_argument("--shard", default="0/1", help="i/n: render every n-th chunk starting at i (queue jobs)")
    ap.add_argument("--no-skip", action="store_true", help="re-render frames that already exist")
    ap.add_argument("--verify", type=int, default=0, metavar="N", help="regenerate N frames and compare bytes")
    ap.add_argument("--emit-jobs", type=int, default=0, metavar="N",
                    help="print N shard commands (one per line) for the overnight job queue and exit")
    ap.add_argument("--report", action="store_true", help="print completion, GPU-hours and disk use, write report.json")
    ap.add_argument("--checksums", action="store_true", help="write SHA256SUMS for the finished dataset")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.emit_jobs:
        if not args.out:
            raise SystemExit("--out is required with --emit-jobs")
        for i in range(args.emit_jobs):
            print(f"python tools/make_dataset.py --config {args.config.as_posix()} --out {args.out.as_posix()} "
                  f"--backend {args.backend} --shard {i}/{args.emit_jobs}")
        return 0
    if args.report or args.checksums:
        if not args.out:
            raise SystemExit("--out is required with --report / --checksums")
        if args.report:
            rep = report(cfg, args.out)
            (args.out / "report.json").write_text(json.dumps(rep, indent=2) + "\n")
            print(json.dumps(rep, indent=2))
        if args.checksums:
            print(f"wrote {write_checksums(args.out)}")
        return 0
    print(budget(cfg, args.mrays))
    if args.dry_run:
        return 0
    if not args.out:
        raise SystemExit("--out is required unless --dry-run")
    tool = find_tool(args.bin_dir, "lumen_dataset")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.verify:
        return 0 if verify(tool, cfg, args.out, args.backend, args.verify) else 1

    i, n = (int(x) for x in args.shard.split("/"))
    work = [c for k, c in enumerate(chunks(cfg)) if k % n == i]
    rendered, gpu_ms = run_chunks(tool, cfg, work, args.out, args.backend, not args.no_skip)
    print(f"rendered {rendered} frame(s), {gpu_ms / 3.6e6:.3f} GPU-h of kernel time")
    write_manifest(cfg, args.out, args.backend, args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
