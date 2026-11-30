#!/usr/bin/env python3
"""Render a preview of every scene in scenes/ (#18) and a contact sheet.

    python tools/render_scene_library.py                    # -> docs/scenes/
    python tools/render_scene_library.py --res 320 --spp 128 --out /tmp/previews

For each scenes/*.json it renders three orbit frames (first, middle, last) with the
multithreaded CPU back end, writes <name>.png (the middle frame) and a contact sheet
contact_sheet.png (one row per scene: its three frames), plus previews.md recording what
was rendered. NumPy only. The previews are for looking at; they are not results rows.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lumen_exr  # noqa: E402
from capture_env import capture  # noqa: E402
from render_demo import tonemap, tool, write_png  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
ORDER = ["s0_furnace", "s1_cornell", "s2_mirror_glass", "s4_unseen", "demo",
         "cornell", "mirror_glass", "studio", "mesh_cluster", "checker", "gallery", "held_out"]



def render(binary: str, scene: Path, frame: int, frames: int, res: int, spp: int, exr: Path) -> dict:
    cmd = [binary, "--scene", str(scene), "--backend", "cpu", "--res", f"{res}x{res}", "--spp", str(spp),
           "--frame", str(frame), "--frames", str(frames), "--exr", str(exr), "--json"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "apps")
    ap.add_argument("--scenes", type=Path, default=REPO / "scenes")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "scenes")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--frames", type=int, default=24, help="orbit length the frames are picked from")
    ap.add_argument("--only", nargs="*", help="scene names to render")
    args = ap.parse_args()

    binary = tool(args.bin_dir, "lumen_render")
    args.out.mkdir(parents=True, exist_ok=True)
    names = [n for n in ORDER if (args.scenes / f"{n}.json").exists()]
    names += sorted(p.stem for p in args.scenes.glob("*.json") if p.stem not in names)
    if args.only:
        names = [n for n in names if n in args.only]

    picks = [0, args.frames // 2, args.frames - 1]
    rows, notes = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name in names:
            scene = args.scenes / f"{name}.json"
            imgs = []
            for k in picks:
                exr = Path(tmp) / f"{name}_{k}.exr"
                stats = render(binary, scene, k, args.frames, args.res, args.spp, exr)
                imgs.append(tonemap(lumen_exr.read_rgb(exr)))
            write_png(args.out / f"{name}.png", imgs[1])
            rows.append(np.concatenate(imgs, axis=1))
            notes.append((name, stats["ms"] / 1000))
            print(f"{name}: frames {picks} of {args.frames}")
    sheet = np.concatenate(rows, axis=0)
    sheet = sheet.reshape(sheet.shape[0] // 2, 2, sheet.shape[1] // 2, 2, 3).mean(axis=(1, 3))  # 2x box downsample
    write_png(args.out / "contact_sheet.png", sheet)

    env = capture()
    lines = ["# Scene library previews", "",
             f"Rendered by `tools/render_scene_library.py` at {args.res}x{args.res}, {args.spp} spp, "
             f"orbit frames {picks} of {args.frames}, CPU back end. Previews are for looking at; "
             "they are not results.", "",
             f"commit `{env.get('commit', '?')}` (dirty: {env.get('dirty', '?')}), "
             f"{env.get('cpu', '?')}, {env.get('logical_cores', '?')} logical cores", "", "| scene | preview |", "|---|---|"]
    lines += [f"| `{n}` | ![{n}]({n}.png) |" for n, _ in notes]
    lines += ["", "![contact sheet](contact_sheet.png)", ""]
    (args.out / "previews.md").write_text("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
