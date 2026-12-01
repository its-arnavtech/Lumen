"""Tests for tools/run_e1.py: the statistics helpers and a small end-to-end run.

    python -m unittest discover -s tools/tests -v

The end-to-end test needs the lumen_render binary (ctest passes LUMEN_BIN_DIR).
"""

import csv
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import run_e1  # noqa: E402


class StatsTest(unittest.TestCase):
    def test_fit_slope_recovers_a_power_law(self):
        spp = [1, 4, 16, 64, 256]
        for exponent in (-0.5, -0.3, -1.0):
            slope, icpt, se = run_e1.fit_slope(spp, [2.0 * s ** exponent for s in spp])
            self.assertAlmostEqual(slope, exponent, places=9)
            self.assertAlmostEqual(10 ** icpt, 2.0, places=9)
            self.assertAlmostEqual(se, 0.0, places=9)

    def test_fit_slope_standard_error_grows_with_scatter(self):
        spp = [1, 4, 16, 64, 256]
        clean = run_e1.fit_slope(spp, [s ** -0.5 for s in spp])[2]
        wobbly = run_e1.fit_slope(spp, [s ** -0.5 * f for s, f in zip(spp, (1.2, 0.8, 1.15, 0.9, 1.1))])[2]
        self.assertGreater(wobbly, clean + 1e-3)

    def test_rmse(self):
        a = np.zeros((4, 4, 3))
        self.assertEqual(run_e1.rmse(a, a), 0.0)
        self.assertAlmostEqual(run_e1.rmse(a, a + 2.0), 2.0)
        b = a.copy()
        b[0, 0, 0] = 4.0  # one value of 48 off by 4
        self.assertAlmostEqual(run_e1.rmse(a, b), math.sqrt(16.0 / 48.0))


@unittest.skipUnless(os.environ.get("LUMEN_BIN_DIR"), "needs LUMEN_BIN_DIR (run through ctest)")
class EndToEndTest(unittest.TestCase):
    def test_quick_run_writes_logged_rows_and_passes_h1(self):
        proc = subprocess.run([sys.executable, str(TOOLS / "run_e1.py"), "--quick", "--backend", "cpu",
                               "--bin-dir", os.environ["LUMEN_BIN_DIR"]], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = Path(next(l for l in proc.stdout.splitlines() if l.startswith("wrote ") and l.endswith("rmse_vs_spp.svg"))
                   .split(" ", 1)[1]).parent
        for name in ("furnace_latest.csv", "rmse_latest.csv", "rmse_vs_spp.svg", "s1_spp_ladder.png", "summary.md"):
            self.assertTrue((out / name).exists(), name)
        with (out / "rmse_latest.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["spp"]) for r in rows], [1, 4, 16, 64])
        for r in rows:
            self.assertTrue(r["commit"] and r["cpu"] and r["date"])  # NFR-6 columns
        rmse = [float(r["rmse"]) for r in rows]
        self.assertTrue(all(a > b for a, b in zip(rmse, rmse[1:])), rmse)  # more samples, less error
        self.assertIn("H1 **PASS**", (out / "summary.md").read_text())


if __name__ == "__main__":
    unittest.main()
