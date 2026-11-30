"""Smoke test for tools/render_demo.py at a tiny size (needs LUMEN_BIN_DIR)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent


class RenderDemoTest(unittest.TestCase):
    def test_tiny_demo(self):
        bin_dir = os.environ.get("LUMEN_BIN_DIR")
        if not bin_dir:
            self.skipTest("LUMEN_BIN_DIR not set")
        out = Path(tempfile.mkdtemp(prefix="lumen_demo_"))
        try:
            r = subprocess.run([sys.executable, str(TOOLS / "render_demo.py"), "--out", str(out), "--bin-dir", bin_dir,
                                "--backend", "host", "--res", "32", "--frames", "2", "--hero-ref-spp", "4",
                                "--orbit-ref-spp", "4"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            hero = out / "hero"
            for name in ("ref.exr", "albedo.exr", "normal.exr", "depth.exr", "beauty_s0.exr", "beauty_s7.exr"):
                self.assertTrue((hero / name).exists(), name)
            self.assertTrue((out / "orbit" / "manifest.json").exists())
            self.assertTrue((out / "orbit" / "demo" / "0001" / "frame.json").exists())
            for name in ("hero_noisy_vs_reference.png", "hero_aovs.png", "orbit_contact_sheet.png"):
                self.assertTrue((out / "previews" / name).exists(), name)
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
