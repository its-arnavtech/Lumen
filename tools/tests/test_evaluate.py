"""Tests for tools/evaluate.py on a tiny synthetic dataset with known answers.

    python -m unittest discover -s tools/tests -v
"""

import csv
import json
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import evaluate as E  # noqa: E402
import lumen_exr  # noqa: E402
import lumen_metrics as M  # noqa: E402

H = W = 16


def build(root: Path):
    """2 scenes x 2 frames, 2 noisy seeds. ref is a ramp; noisy = ref + a fixed offset per seed."""
    rng = np.random.default_rng(0)
    data, good, half = root / "data", root / "good", root / "half"
    for scene in ("a", "b"):
        for f in range(2):
            name = f"{f:04d}"
            d = data / scene / name
            d.mkdir(parents=True)
            ref = (np.linspace(0.1, 0.8, W)[None, :, None] * np.ones((H, W, 3))).astype(np.float32) * (1 + 0.1 * f)
            lumen_exr.write_rgb(d / "ref.exr", ref)
            for k in (0, 1):
                lumen_exr.write_rgb(d / f"beauty_s{k}.exr", np.clip(ref + 0.05 * (k + 1), 0, None).astype(np.float32))
            (d / "frame.json").write_text(json.dumps({"render_ms": 30.0, "reference_ms": 20.0}))
            for m, scale in ((good, 0.0), (half, 0.5)):
                out = m / scene / name
                out.mkdir(parents=True)
                for k in (0, 1):
                    noisy = lumen_exr.read_rgb(d / f"beauty_s{k}.exr")
                    lumen_exr.write_rgb(out / f"denoised_s{k}.exr", (ref + scale * (noisy - ref)).astype(np.float32))
                (out / "timing.json").write_text(json.dumps({"median_ms": 2.0 if m is good else 8.0, "device": "cuda", "synchronized": True}))
    (data / "manifest.json").write_text(json.dumps({
        "scenes": {"test": ["a", "b"]}, "splits": {"test": [{"scene": "a", "frames": [0, 2]}, {"scene": "b", "frames": [0, 1]}]},
        "frames": {"a": 2, "b": 2}}))
    return data, good, half


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data, self.good, self.half = build(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def run_eval(self, **kw):
        methods = {"good": self.good, "half": self.half}
        return E.evaluate(self.data, methods, kw.get("split", "test"), None, None, kw.get("seeds"), True)

    def test_split_selects_the_manifest_frames(self):
        rows = self.run_eval()
        frames = {(r["scene"], r["frame"]) for r in rows}
        self.assertEqual(frames, {("a", "0000"), ("a", "0001"), ("b", "0000")})  # b frame 1 is outside the split
        self.assertEqual(len(rows), 3 * 2 * 3)  # frames x seeds x (noisy, good, half)

    def test_perfect_method_scores_perfectly_and_noisy_matches_direct_metrics(self):
        rows = self.run_eval()
        for r in (x for x in rows if x["method"] == "good"):
            self.assertEqual(r["status"], "ok")
            self.assertEqual(r["rmse_linear"], 0.0)
            self.assertEqual(r["psnr_linear"], M.PSNR_CAP)
            self.assertAlmostEqual(r["ssim_gamma"], 1.0, places=6)
        r = next(x for x in rows if x["method"] == "noisy" and x["scene"] == "a" and x["frame"] == "0000" and x["seed"] == 1)
        d = self.data / "a" / "0000"
        direct = M.image_metrics(lumen_exr.read_rgb(d / "beauty_s1.exr"), lumen_exr.read_rgb(d / "ref.exr"))
        for k, v in direct.items():
            self.assertAlmostEqual(r[k], v, places=9)
        self.assertAlmostEqual(r["rmse_linear"], 0.1, places=3)  # offset 0.05 * (seed + 1) = 0.10 for seed 1

    def test_half_denoised_error_is_half_the_noisy_error(self):
        rows = self.run_eval()
        pick = lambda m: next(x for x in rows if x["method"] == m and x["scene"] == "a" and x["frame"] == "0001" and x["seed"] == 0)
        self.assertAlmostEqual(pick("half")["rmse_linear"], pick("noisy")["rmse_linear"] / 2, delta=2e-4)  # EXR is half-float

    def test_runtime_columns(self):
        rows = self.run_eval()
        noisy = next(x for x in rows if x["method"] == "noisy")
        half = next(x for x in rows if x["method"] == "half")
        self.assertEqual(noisy["render_ms_per_noisy"], 5.0)  # (30 - 20) / 2 seeds
        self.assertEqual(noisy["denoise_ms"], 0.0)
        self.assertEqual(half["denoise_ms"], 8.0)
        self.assertEqual(half["end_to_end_ms"], 13.0)
        self.assertEqual((half["device"], half["synchronized"]), ("cuda", True))

    def test_missing_and_mismatched_outputs_are_flagged_not_dropped(self):
        (self.half / "a" / "0001" / "denoised_s1.exr").unlink()
        lumen_exr.write_rgb(self.half / "a" / "0000" / "denoised_s0.exr", np.zeros((H, W + 2, 3), np.float32))
        rows = self.run_eval()
        status = {(r["scene"], r["frame"], r["seed"]): r["status"] for r in rows if r["method"] == "half"}
        self.assertEqual(status[("a", "0001", 1)], "missing")
        self.assertEqual(status[("a", "0000", 0)], "shape_mismatch")
        summ = {(r["method"], r["scene"]): r for r in E.summarize(rows)}
        self.assertEqual(summ[("half", "all")]["missing_images"], 2)
        self.assertEqual(summ[("half", "all")]["frames"], 3)  # frame a/0001 still has seed 0, a/0000 has seed 1

    def test_summary_is_mean_min_max_over_frames_with_seeds_averaged_first(self):
        rows = self.run_eval()
        s = next(r for r in E.summarize(rows) if r["method"] == "noisy" and r["scene"] == "all")
        per_frame = []
        for scene, frame in (("a", "0000"), ("a", "0001"), ("b", "0000")):
            per_frame.append(np.mean([x["rmse_linear"] for x in rows if x["method"] == "noisy" and x["scene"] == scene
                                      and x["frame"] == frame]))
        self.assertAlmostEqual(s["rmse_linear_mean"], float(np.mean(per_frame)), places=9)
        self.assertAlmostEqual(s["rmse_linear_min"], float(np.min(per_frame)), places=9)
        self.assertAlmostEqual(s["rmse_linear_max"], float(np.max(per_frame)), places=9)
        self.assertEqual(s["frames"], 3)

    def test_command_line_writes_csv_with_environment_and_valid_charts(self):
        import subprocess
        out = self.root / "eval"
        proc = subprocess.run([sys.executable, str(TOOLS / "evaluate.py"), "--data", str(self.data), "--split", "test",
                               "--methods", f"good={self.good}", f"half={self.half}", "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        with (out / "evaluation.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(rows and all(r["commit"] and r["cpu"] for r in rows))
        for name in ("psnr_gamma.svg", "ssim_gamma.svg", "rmse_linear.svg", "runtime.svg"):
            ET.parse(out / name)  # well-formed XML
        self.assertIn("| good |", (out / "summary.md").read_text())
        self.assertTrue((out / "summary.csv").exists())

    def test_methods_root_discovery(self):
        root = self.root / "all_methods"
        root.mkdir()
        try:
            (root / "m1").symlink_to(self.good, target_is_directory=True)
        except OSError:  # Windows without Developer Mode cannot create symlinks
            shutil.copytree(self.good, root / "m1")
        (root / "empty").mkdir()
        found = E.discover_methods(root, [f"extra={self.half}"])
        self.assertEqual(sorted(found), ["extra", "m1"])


if __name__ == "__main__":
    unittest.main()
