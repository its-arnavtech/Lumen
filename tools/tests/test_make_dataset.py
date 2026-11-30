"""Tests for tools/make_dataset.py (needs LUMEN_BIN_DIR for the rendering tests)."""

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
sys.path.insert(0, str(TOOLS))
import lumen_exr  # noqa: E402
import make_dataset  # noqa: E402

MINI = {
    "name": "mini",
    "resolution": [24, 16],
    "noisy_spp": 1,
    "seeds": 2,
    "ref_spp": 16,
    "aov_spp": 2,
    "scenes": {"s1_cornell": {"frames": 3}, "s4_unseen": {"frames": 1}},
    "split": {"train": [{"scene": "s1_cornell", "frames": [0, 2]}],
              "val": [{"scene": "s1_cornell", "frames": [2, 3]}],
              "test": ["s4_unseen"]},
}


class BudgetTests(unittest.TestCase):
    def test_budget_matches_pdd_formula(self):
        cfg = dict(MINI, resolution=[512, 512], seeds=8, ref_spp=2048, aov_spp=16,
                   scenes={"a": {"frames": 1}}, split={"train": ["a"]})
        text = make_dataset.budget(make_dataset.load_config_dict(cfg), [50])
        # PDD §7.3: 512^2 px x 2048 spp x 8 rays ~ 4.3 G rays per reference frame -> ~86 s at 50 Mrays/s.
        self.assertIn("4.32 G", text)
        self.assertIn("86.3 s per frame", text)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        bin_dir = os.environ.get("LUMEN_BIN_DIR")
        if not bin_dir:
            self.skipTest("LUMEN_BIN_DIR not set")
        self.bin_dir = bin_dir
        self.tmp = Path(tempfile.mkdtemp(prefix="lumen_ds_"))
        self.cfg_path = self.tmp / "mini.json"
        self.cfg_path.write_text(json.dumps(MINI))
        self.out = self.tmp / "out"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_driver(self, *extra):
        return subprocess.run([sys.executable, str(TOOLS / "make_dataset.py"), "--config", str(self.cfg_path),
                               "--out", str(self.out), "--bin-dir", self.bin_dir, "--backend", "host", *extra],
                              capture_output=True, text=True)

    def test_generate_resume_verify(self):
        r = self.run_driver()
        self.assertEqual(r.returncode, 0, r.stderr)
        m = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(m["schema_version"], 1)
        self.assertEqual(m["scenes"], {"train": ["s1_cornell"], "val": ["s1_cornell"], "test": ["s4_unseen"]})
        self.assertEqual(m["splits"]["test"], [{"scene": "s4_unseen", "frames": [0, 1]}])
        self.assertEqual(m["seeds"], [0, 1])
        for scene, n in (("s1_cornell", 3), ("s4_unseen", 1)):
            for f in range(n):
                d = self.out / scene / f"{f:04d}"
                for name in ("albedo", "normal", "depth", "ref", "beauty_s0", "beauty_s1"):
                    self.assertTrue((d / f"{name}.exr").exists(), d / name)
                info = json.loads((d / "frame.json").read_text())
                self.assertEqual(info["seeds"]["noisy"], [1000 + 1024 * f, 1000 + 1024 * f + 1])
        ref = lumen_exr.read_rgb(self.out / "s1_cornell" / "0001" / "ref.exr")
        noisy = lumen_exr.read_rgb(self.out / "s1_cornell" / "0001" / "beauty_s0.exr")
        self.assertEqual(ref.shape, (16, 24, 3))
        self.assertTrue(np.isfinite(ref).all())
        self.assertFalse(np.array_equal(ref, noisy))
        # Noisy seeds differ from each other.
        n1 = lumen_exr.read_rgb(self.out / "s1_cornell" / "0001" / "beauty_s1.exr")
        self.assertFalse(np.array_equal(noisy, n1))

        r = self.run_driver()  # resume: everything is skipped
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.count("(skipped)"), 4)

        r = self.run_driver("--verify", "2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.count("identical"), 2)

        r = self.run_driver("--report", "--checksums")
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = json.loads((self.out / "report.json").read_text())
        self.assertEqual((rep["frames_done"], rep["frames_expected"]), (4, 4))
        self.assertGreater(rep["bytes"], 0)
        sums = (self.out / "SHA256SUMS").read_text().splitlines()
        self.assertIn("manifest.json", " ".join(sums))
        self.assertEqual(sum(".exr" in line for line in sums), 4 * 6)

    def test_emit_jobs(self):
        r = self.run_driver("--emit-jobs", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        lines = r.stdout.strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[2].endswith("--shard 2/3"))


if __name__ == "__main__":
    unittest.main()
