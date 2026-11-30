#!/usr/bin/env python3
"""Render the final-demo assets (G5, #40) with one command.

    python tools/render_demo.py                     # -> renders/demo/
    python tools/render_demo.py --out renders/demo --res 512 --frames 48

Produces, under --out:
  hero/            one 512x512 still in the data-contract layout: beauty_s0..s7 (1 spp),
                   albedo/normal/depth, ref.exr (4096 spp) - the side-by-side for the slides
  orbit/           a camera orbit (manifest.json + frames) for the replay viewer and the denoiser
  previews/        PNGs: noisy | reference halves, AOV strip, and an orbit contact sheet
Denoise the hero frame and the orbit with the denoiser's inference script (#28) and open
the folders in the replay viewer (#26).

Standard library + NumPy (for the previews).
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumen_exr  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def write_png(path: Path, rgb: np.ndarray) -> None:
    img = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\0" + img[y].tobytes() for y in range(h))

    def chunk(t: bytes, c: bytes) -> bytes:
        return struct.pack(">I", len(c)) + t + c + struct.pack(">I", zlib.crc32(t + c) & 0xFFFFFFFF)

    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def tonemap(x: np.ndarray) -> np.ndarray:
    """sRGB transfer of linear radiance (clamped), for previews only."""
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def tool(bin_dir: Path, name: str) -> str:
    for c in (bin_dir / f"{name}.exe", bin_dir / name):
        if c.exists():
            return str(c)
    raise SystemExit(f"{name} not found in {bin_dir}; build first")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "renders" / "demo")
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--hero-ref-spp", type=int, default=4096)
    ap.add_argument("--frames", type=int, default=48, help="orbit frames for the viewer")
    ap.add_argument("--orbit-ref-spp", type=int, default=1024)
    ap.add_argument("--backend", default="gpu", choices=["gpu", "host"])
    args = ap.parse_args()
    out = args.out
    (out / "previews").mkdir(parents=True, exist_ok=True)

    # 1. Hero still from the scene's composed camera.
    ds = tool(args.bin_dir, "lumen_dataset")
    common = ["--scene", "demo", "--res", f"{args.res}x{args.res}", "--seeds", "8", "--noisy-spp", "1",
              "--aov-spp", "32", "--backend", args.backend]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([ds, *common, "--out", tmp, "--frames", "0:1", "--total-frames", "1", "--static-camera",
                        "--ref-spp", str(args.hero_ref_spp), "--base-seed", "777"], check=True, capture_output=True)
        hero = out / "hero"
        if hero.exists():
            for p in hero.iterdir():
                p.unlink()
        hero.mkdir(parents=True, exist_ok=True)
        for p in (Path(tmp) / "demo" / "0000").iterdir():
            p.replace(hero / p.name)
    print(f"hero frame -> {hero}", flush=True)

    # 2. Orbit for the viewer, through the regular dataset driver (manifest + resumable).
    cfg = {"name": "demo_orbit", "description": "Final-demo orbit (G5)", "resolution": [args.res, args.res],
           "noisy_spp": 1, "seeds": 2, "ref_spp": args.orbit_ref_spp, "aov_spp": 16, "base_seed": 5000,
           "scenes": {"demo": {"frames": args.frames}}, "split": {"test": ["demo"]}}
    cfg_path = out / "demo_orbit.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    subprocess.run([sys.executable, str(REPO / "tools" / "make_dataset.py"), "--config", str(cfg_path),
                    "--out", str(out / "orbit"), "--bin-dir", str(args.bin_dir), "--backend", args.backend],
                   check=True)

    # 3. Previews.
    noisy = lumen_exr.read_rgb(hero / "beauty_s0.exr")
    ref = lumen_exr.read_rgb(hero / "ref.exr")
    w = noisy.shape[1]
    split = np.concatenate([noisy[:, : w // 2], ref[:, w // 2:]], axis=1)
    split[:, w // 2 - 1: w // 2 + 1] = 1.0  # divider
    write_png(out / "previews" / "hero_noisy_vs_reference.png", tonemap(split))
    write_png(out / "previews" / "hero_noisy_1spp.png", tonemap(noisy))
    write_png(out / "previews" / "hero_reference.png", tonemap(ref))
    alb = lumen_exr.read_rgb(hero / "albedo.exr")
    nrm = lumen_exr.read_rgb(hero / "normal.exr") * 0.5 + 0.5
    dep = lumen_exr.read_channel(hero / "depth.exr", "Z")
    dep = np.repeat((dep / max(float(np.percentile(dep, 98)), 1e-6))[..., None], 3, axis=-1)
    write_png(out / "previews" / "hero_aovs.png", np.concatenate([tonemap(alb), np.clip(nrm, 0, 1), np.clip(dep, 0, 1)], 1))
    frames = sorted((out / "orbit" / "demo").glob("*/ref.exr"))
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, min(6, len(frames))).astype(int)]
    sheet = np.concatenate([tonemap(lumen_exr.read_rgb(p)) for p in picks], axis=1)
    write_png(out / "previews" / "orbit_contact_sheet.png", sheet)
    print(f"previews -> {out / 'previews'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
