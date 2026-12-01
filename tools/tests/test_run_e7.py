"""Tests for tools/run_e7.py: the E7 arithmetic and an end-to-end smoke run.

    python -m unittest discover -s tools/tests -v

The end-to-end tests need the lumen_render and lumen_bench binaries (ctest passes LUMEN_BIN_DIR) and a build
with a CUDA back end: a real one, or the CPU emulation (-DLUMEN_CUDA_EMU=ON), which they run with
--allow-emulated into a temporary directory. They skip on a CPU-only build.
"""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import lumen_exr  # noqa: E402
import run_e7  # noqa: E402


class ArithmeticTest(unittest.TestCase):
    SPP = [1, 2, 4, 8, 16]
    PSNR = [16.0, 18.0, 20.0, 22.0, 24.0]

    def test_ladder(self):
        self.assertEqual(run_e7.ladder_up_to(256), [1, 2, 4, 8, 16, 32, 64, 128, 256])
        self.assertEqual(run_e7.ladder_up_to(10), [1, 2, 4, 8])

    def test_discrete_n_is_the_smallest_spp_that_reaches_the_target(self):
        self.assertEqual(run_e7.discrete_n(self.SPP, self.PSNR, 20.0), 4)    # exact match counts
        self.assertEqual(run_e7.discrete_n(self.SPP, self.PSNR, 20.1), 8)
        self.assertEqual(run_e7.discrete_n(self.SPP, self.PSNR, 10.0), 1)    # already matched by one sample
        self.assertIsNone(run_e7.discrete_n(self.SPP, self.PSNR, 24.5))      # beyond the ladder

    def test_discrete_n_ignores_a_noisy_dip_after_the_match(self):
        self.assertEqual(run_e7.discrete_n([1, 2, 4], [15.0, 19.0, 18.5], 18.8), 2)

    def test_interpolated_n_is_linear_in_log_spp(self):
        self.assertAlmostEqual(run_e7.interpolated_n(self.SPP, self.PSNR, 21.0), 2 ** 2.5)  # halfway between 4 and 8
        self.assertAlmostEqual(run_e7.interpolated_n(self.SPP, self.PSNR, 20.0), 4.0)
        self.assertAlmostEqual(run_e7.interpolated_n(self.SPP, self.PSNR, 5.0), 1.0)
        self.assertIsNone(run_e7.interpolated_n(self.SPP, self.PSNR, 30.0))
        n = run_e7.interpolated_n(self.SPP, self.PSNR, 21.3)
        self.assertTrue(4 < n < run_e7.discrete_n(self.SPP, self.PSNR, 21.3))

    def test_effective_speedup_formula(self):
        # PoC E7: N x t(1 spp) / (t(1 spp) + t(denoise))
        self.assertAlmostEqual(run_e7.effective_speedup(8, 2.0, 6.0), 8 * 2.0 / 8.0)
        self.assertAlmostEqual(run_e7.effective_speedup(32, 1.5, 0.0), 32.0)      # free denoiser: N
        self.assertAlmostEqual(run_e7.effective_speedup(1, 1.0, 3.0), 0.25)       # no gain, pure cost: below 1

    def test_break_even_denoise_time_gives_a_speedup_of_one(self):
        for n in (2, 8, 64):
            t1 = 1.7
            self.assertAlmostEqual(run_e7.effective_speedup(n, t1, run_e7.breakeven_ms(n, t1)), 1.0)

    def test_h6_needs_a_fast_denoiser_and_a_speedup_above_one(self):
        self.assertTrue(run_e7.h6_verdict(19.9, 1.01))
        self.assertFalse(run_e7.h6_verdict(20.0, 5.0))    # "under 20 ms"
        self.assertFalse(run_e7.h6_verdict(5.0, 1.0))     # "above 1"
        self.assertFalse(run_e7.h6_verdict(5.0, 0.7))

    def test_evaluate_h6_reports_a_lower_bound_when_the_ladder_is_too_short(self):
        rows = [{"spp": s, "psnr_gamma": p, "psnr_linear": p - 10} for s, p in zip(self.SPP, self.PSNR)]
        den = {"metrics": {"psnr_gamma": 30.0, "psnr_linear": 20.0}, "ms": 4.0}
        h6 = run_e7.evaluate_h6(rows, 1.0, den, "psnr_gamma")
        self.assertIsNone(h6["n_discrete"])
        self.assertTrue(h6["n_is_lower_bound"])
        self.assertAlmostEqual(h6["speedup"], 16 * 1.0 / 5.0)          # N = 16, the largest rendered
        self.assertTrue(h6["pass_h6"])
        h6 = run_e7.evaluate_h6(rows, 1.0, {**den, "metrics": {"psnr_gamma": 19.0, "psnr_linear": 9.0}}, "psnr_gamma")
        self.assertEqual(h6["n_discrete"], 4)
        self.assertFalse(h6["n_is_lower_bound"])
        self.assertAlmostEqual(h6["speedup"], 4 / 5.0)
        self.assertFalse(h6["pass_h6"])                                # speedup below 1: reported, not hidden

    def test_numbers_from_emulation_or_cpu_may_not_go_under_results(self):
        results = run_e7.REPO / "results" / "e7"
        self.assertFalse(run_e7.results_dir_allowed(results, target_valid=False))
        self.assertFalse(run_e7.results_dir_allowed(run_e7.REPO / "results" / "x" / "y", target_valid=False))
        self.assertTrue(run_e7.results_dir_allowed(results, target_valid=True))
        self.assertTrue(run_e7.results_dir_allowed(Path(tempfile.gettempdir()) / "e7", target_valid=False))

    def test_plot_is_valid_svg_with_and_without_a_denoiser_line(self):
        rows = [{"spp": s, "psnr_gamma": p} for s, p in zip(self.SPP, self.PSNR)]
        with tempfile.TemporaryDirectory() as t:
            for den in (None, 21.5):
                p = Path(t) / "p.svg"
                run_e7.svg_psnr(p, "title", rows, "psnr_gamma", den, "denoised")
                root = ET.fromstring(p.read_text())
                self.assertTrue(root.tag.endswith("svg"))
                self.assertEqual("stroke-dasharray" in p.read_text(), den is not None)


def read_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def _gpu_build():
    """('gpu build usable', 'emulated') from LUMEN_BIN_DIR, or (False, False) when there is no CUDA back end."""
    bin_dir = os.environ.get("LUMEN_BIN_DIR")
    if not bin_dir:
        return False, False
    try:
        dev = run_e7.device_of(run_e7.find_exe(Path(bin_dir), "lumen_render"))
    except SystemExit:
        return False, False
    return dev["device"] is not None, dev["emulated"]


HAS_GPU, EMULATED = _gpu_build()


@unittest.skipUnless(HAS_GPU, "needs LUMEN_BIN_DIR with a CUDA (or CUDA-emulated) build")
class EndToEndTest(unittest.TestCase):
    @staticmethod
    def run_e7(*extra, out):
        cmd = [sys.executable, str(TOOLS / "run_e7.py"), "--quick", "--bin-dir", os.environ["LUMEN_BIN_DIR"],
               "--out", str(out), *extra]
        if EMULATED:
            cmd.append("--allow-emulated")
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_skipped_denoiser_still_logs_the_ladder_and_the_one_spp_time(self):
        with tempfile.TemporaryDirectory() as t:
            out, work = Path(t) / "out", Path(t) / "work"
            proc = self.run_e7("--work-dir", str(work), out=out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            for name in ("psnr_latest.csv", "h6_latest.csv", "psnr_vs_spp.svg", "summary.md"):
                self.assertTrue((out / name).exists(), name)
            rows = read_rows(out / "psnr_latest.csv")
            self.assertEqual([int(r["spp"]) for r in rows], [1, 2, 4, 8, 16])
            for r in rows:
                self.assertTrue(r["commit"] and r["cpu"] and r["date"] and r["device"])  # NFR-6 columns
                self.assertEqual(r["emulated"], str(EMULATED))
            psnr = [float(r["psnr_gamma"]) for r in rows]
            self.assertTrue(all(a < b for a, b in zip(psnr, psnr[1:])), psnr)            # more samples, better
            h6 = read_rows(out / "h6_latest.csv")[0]
            self.assertEqual(h6["denoiser"], "skipped")
            self.assertGreater(float(h6["t1spp_ms_median"]), 0.0)
            self.assertEqual(int(h6["t1spp_repeats"]), 5)
            self.assertIn("Skipped: no denoiser output supplied", (out / "summary.md").read_text())
            # the denoiser's input frame follows the data contract
            frame = work / "data" / "s2_mirror_glass" / "0000"
            for name in ("beauty_s0.exr", "albedo.exr", "normal.exr", "depth.exr", "ref.exr", "frame.json"):
                self.assertTrue((frame / name).exists(), name)

    def test_a_denoiser_is_scored_and_h6_is_evaluated_through_the_hook(self):
        with tempfile.TemporaryDirectory() as t:
            out, work, den_root = Path(t) / "out", Path(t) / "work", Path(t) / "den"
            first = self.run_e7("--work-dir", str(work), out=out)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            frame = work / "data" / "s2_mirror_glass" / "0000"
            ref = lumen_exr.read_rgb(frame / "ref.exr").astype(np.float32)
            d = den_root / "fake" / "s2_mirror_glass" / "0000"
            d.mkdir(parents=True)
            noise = np.random.default_rng(0).normal(0, 0.02, ref.shape).astype(np.float32)
            lumen_exr.write_rgb(d / "denoised_s0.exr", ref + noise)           # a denoiser that is almost perfect
            # Its time is relative to the measured 1-spp render: a fixed 3 ms only beats break-even when the
            # render is slow (emulation); a real GPU renders the --quick frame in tens of microseconds.
            t1_first = float(read_rows(out / "h6_latest.csv")[0]["t1spp_ms_median"])
            t_den = 0.5 * t1_first
            (d / "timing.json").write_text(json.dumps({"median_ms": t_den, "device": "cuda:0", "synchronized": True}))
            out2 = Path(t) / "out2"
            proc = self.run_e7("--work-dir", str(work), "--reuse", "--denoised-root", str(den_root), "--method", "fake",
                               out=out2)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            h6 = read_rows(out2 / "h6_latest.csv")[0]
            self.assertEqual(h6["denoiser"], "fake")
            self.assertEqual(h6["n_is_lower_bound"], "True")                  # better than 16 spp: N > largest rendered
            self.assertGreater(float(h6["effective_speedup"]), 1.0)
            t1 = float(h6["t1spp_ms_median"])
            self.assertAlmostEqual(float(h6["effective_speedup"]), 16 * t1 / (t1 + t_den), places=6)
            if EMULATED:                                                      # emulated renders are never H6 evidence
                self.assertEqual(h6["h6_valid"], "False")
                self.assertEqual(h6["pass_h6"], "")
                self.assertIn("not evaluated", (out2 / "summary.md").read_text())
            else:
                self.assertEqual(h6["h6_valid"], "True")

    def test_a_cpu_denoiser_timing_is_flagged_not_valid_for_h6(self):
        with tempfile.TemporaryDirectory() as t:
            out, work, den_root = Path(t) / "out", Path(t) / "work", Path(t) / "den"
            self.assertEqual(self.run_e7("--work-dir", str(work), out=out).returncode, 0)
            frame = work / "data" / "s2_mirror_glass" / "0000"
            d = den_root / "cpu_method" / "s2_mirror_glass" / "0000"
            d.mkdir(parents=True)
            lumen_exr.write_rgb(d / "denoised_s0.exr", lumen_exr.read_rgb(frame / "beauty_s0.exr"))
            (d / "timing.json").write_text(json.dumps({"median_ms": 9.0, "device": "cpu", "synchronized": True}))
            proc = self.run_e7("--work-dir", str(work), "--reuse", "--denoised-root", str(den_root), "--method",
                               "cpu_method", out=Path(t) / "out2")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            h6 = read_rows(Path(t) / "out2" / "h6_latest.csv")[0]
            self.assertEqual(h6["denoiser_timing_valid"], "False")
            self.assertEqual(h6["h6_valid"], "False")

    @unittest.skipUnless(EMULATED, "only an emulated build must refuse results/; a real GPU run may write there")
    def test_emulated_numbers_are_refused_under_results(self):
        target = run_e7.REPO / "results" / "e7_refusal_probe"
        proc = self.run_e7(out=target)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing to write", proc.stdout + proc.stderr)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
