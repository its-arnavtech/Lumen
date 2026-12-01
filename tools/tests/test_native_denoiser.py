"""lumen_render --denoise and lumen_denoise end to end (needs LUMEN_BIN_DIR; CPU paths, so CI runs them too).

Uses the small fixture network in tests/fixtures/denoiser; the numbers are not a quality test (the weights are
random), only that the tools wire render -> AOV pass -> denoise -> files correctly.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import lumen_exr  # noqa: E402

WEIGHTS = REPO / "tests" / "fixtures" / "denoiser" / "log1p_depthnorm.lwt"


def tool(name: str) -> Path | None:
    bin_dir = os.environ.get("LUMEN_BIN_DIR")
    if not bin_dir:
        return None
    for p in (Path(bin_dir) / f"{name}.exe", Path(bin_dir) / name):
        if p.is_file():
            return p
    return None


class NativeDenoiserTest(unittest.TestCase):
    def setUp(self):
        self.render, self.denoise = tool("lumen_render"), tool("lumen_denoise")
        if not self.render or not self.denoise:
            self.skipTest("LUMEN_BIN_DIR with lumen_render and lumen_denoise not set")
        self.tmp = Path(tempfile.mkdtemp(prefix="lumen_dn_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_tool(self, *args):
        proc = subprocess.run([str(a) for a in args], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return proc

    def test_render_with_denoise_writes_both_images_and_reports_timings(self):
        proc = self.run_tool(self.render, "--scene", "s1_cornell", "--backend", "cpu", "--res", "36x28", "--spp", "1",
                             "--denoise", WEIGHTS, "--denoise-device", "cpu", "--aov-spp", "4", "--json",
                             "--exr", self.tmp / "den.exr", "--png", self.tmp / "den.png", "--png-noisy", self.tmp / "noisy.png")
        stats = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(stats["denoise_device"], "cpu")
        self.assertGreater(stats["denoise_ms"], 0.0)
        self.assertGreater(stats["aov_ms"], 0.0)
        for name in ("den.exr", "den.png", "noisy.png"):
            self.assertTrue((self.tmp / name).is_file(), name)
        img = lumen_exr.read_rgb(self.tmp / "den.exr")
        self.assertEqual(img.shape, (28, 36, 3))
        self.assertTrue(np.isfinite(img).all() and (img >= 0).all())

    def test_bad_weights_fail_before_rendering(self):
        proc = subprocess.run([str(self.render), "--scene", "s1_cornell", "--denoise", str(self.tmp / "missing.lwt")],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("cannot open weight file", proc.stderr)

    def test_lumen_denoise_on_a_frame_and_a_dataset_split(self):
        data = self.tmp / "data"
        frame = data / "sc" / "0000"
        frame.mkdir(parents=True)
        self.run_tool(self.render, "--scene", "s2_mirror_glass", "--backend", "cpu", "--res", "24x20", "--spp", "1",
                      "--out-dir", frame)
        (frame / "beauty.exr").rename(frame / "beauty_s0.exr")
        manifest = {"schema_version": 1, "resolution": [24, 20], "noisy_spp": 1, "ref_spp": 1, "seeds": [0],
                    "scenes": {"train": [], "val": [], "test": ["sc"]}, "frames": {"sc": 1}, "commit": "0000000"}
        (data / "manifest.json").write_text(json.dumps(manifest))
        self.run_tool(self.denoise, "--weights", WEIGHTS, "--data", data, "--split", "test", "--out", self.tmp / "out",
                      "--device", "cpu")
        out = self.tmp / "out" / "sc" / "0000"
        timing = json.loads((out / "timing.json").read_text())
        self.assertEqual(timing["device"], "cpu")
        self.assertFalse(timing["synchronized"])
        self.assertEqual(lumen_exr.read_rgb(out / "denoised_s0.exr").shape, (20, 24, 3))
        # single-frame mode gives the same pixels
        self.run_tool(self.denoise, "--weights", WEIGHTS, "--frame", frame, "--out", self.tmp / "one", "--device", "cpu")
        a = lumen_exr.read_rgb(out / "denoised_s0.exr")
        b = lumen_exr.read_rgb(self.tmp / "one" / "denoised_s0.exr")
        self.assertTrue(np.array_equal(a, b))


if __name__ == "__main__":
    unittest.main()
