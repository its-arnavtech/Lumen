"""Tests for tools/baselines.py and tools/lumen_metrics.py on synthetic images.

The filters are tested with their documented defaults (baselines.PARAMS), not the tuned file, so a re-tune
cannot change what these tests check.

    python -m unittest discover -s tools/tests -v
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import baselines  # noqa: E402
import lumen_data  # noqa: E402
import lumen_exr  # noqa: E402
import lumen_metrics as M  # noqa: E402

H = W = 48


def edge_scene(seed=0, sigma=0.3):
    """Left half red, right half blue, with a normal + depth discontinuity at the seam; white noise on top."""
    rng = np.random.default_rng(seed)
    clean = np.zeros((H, W, 3), np.float32)
    clean[:, : W // 2] = (0.8, 0.2, 0.2)
    clean[:, W // 2:] = (0.2, 0.3, 0.8)
    normal = np.zeros((H, W, 3), np.float32)
    normal[:, : W // 2] = (0, 0, 1)
    normal[:, W // 2:] = (0.7071, 0, 0.7071)
    depth = np.full((H, W), 3.0, np.float32)
    depth[:, W // 2:] = 4.0
    albedo = np.where(np.arange(W)[None, :, None] < W // 2, 0.8, 0.5).astype(np.float32) * np.ones((H, W, 3), np.float32)
    noisy = (clean + rng.normal(0, sigma, clean.shape)).astype(np.float32)
    return clean, noisy, {"albedo": albedo, "normal": normal, "depth": depth}


class MetricTest(unittest.TestCase):
    def test_identical_images(self):
        a = np.random.default_rng(1).random((20, 20, 3)).astype(np.float32)
        m = M.image_metrics(a, a)
        self.assertEqual(m["rmse_linear"], 0.0)
        self.assertEqual(m["psnr_linear"], M.PSNR_CAP)
        self.assertAlmostEqual(m["ssim_linear"], 1.0, places=9)
        self.assertAlmostEqual(m["ssim_gamma"], 1.0, places=9)

    def test_rmse_and_psnr_known_offset(self):
        a = np.full((16, 16, 3), 0.5, np.float32)
        b = a + 0.1
        self.assertAlmostEqual(M.rmse(a, b), 0.1, places=6)
        self.assertAlmostEqual(M.psnr(a, b), 20.0, places=4)  # 20 log10(1 / 0.1)

    def test_ssim_of_two_constants_matches_the_closed_form(self):
        x, y = 0.3, 0.6
        a, b = np.full((16, 16), x), np.full((16, 16), y)
        c1 = (M.K1) ** 2
        expected = (2 * x * y + c1) / (x * x + y * y + c1)  # variances are zero, so the contrast term is 1
        self.assertAlmostEqual(M.ssim(a, b), expected, places=9)

    def test_ssim_matches_a_brute_force_window(self):
        rng = np.random.default_rng(2)
        a, b = rng.random((14, 13)), rng.random((14, 13))
        r = (np.arange(11) - 5.0)
        w1 = np.exp(-r * r / (2 * 1.5 ** 2))
        w1 /= w1.sum()
        w = np.outer(w1, w1)
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        vals = []
        for y in range(14 - 10):
            for x in range(13 - 10):
                pa, pb = a[y:y + 11, x:x + 11], b[y:y + 11, x:x + 11]
                ma, mb = (w * pa).sum(), (w * pb).sum()
                va, vb = (w * pa * pa).sum() - ma * ma, (w * pb * pb).sum() - mb * mb
                cov = (w * pa * pb).sum() - ma * mb
                vals.append((2 * ma * mb + c1) * (2 * cov + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2)))
        self.assertAlmostEqual(M.ssim(a, b), float(np.mean(vals)), places=9)

    def test_gamma_metrics_clamp_and_encode(self):
        a = np.full((12, 12, 3), 4.0, np.float32)  # over-range radiance clamps to 1 before encoding
        b = np.full((12, 12, 3), 1.0, np.float32)
        self.assertEqual(M.image_metrics(a, b)["rmse_gamma"], 0.0)
        self.assertGreater(M.image_metrics(a, b)["rmse_linear"], 2.9)
        self.assertAlmostEqual(float(M.gamma_encode(np.array(0.5))), 0.5 ** (1 / 2.2), places=12)

    def test_noise_lowers_ssim_and_psnr(self):
        clean, noisy, _ = edge_scene()
        m = M.image_metrics(noisy, clean)
        self.assertLess(m["ssim_linear"], 0.9)
        self.assertLess(m["psnr_linear"], 20)

    def test_shape_mismatch_and_tiny_images_are_errors(self):
        with self.assertRaises(ValueError):
            M.image_metrics(np.zeros((12, 12, 3)), np.zeros((12, 13, 3)))
        with self.assertRaises(ValueError):
            M.ssim(np.zeros((8, 8)), np.zeros((8, 8)))


class BaselineTest(unittest.TestCase):
    def test_constant_image_is_a_fixed_point(self):
        _, _, g = edge_scene()
        flat = np.full((H, W, 3), 0.37, np.float32)
        for m in baselines.METHODS:
            out = baselines.denoise(m, flat, g, baselines.PARAMS[m])
            np.testing.assert_allclose(out, flat, atol=1e-5, err_msg=m)

    def test_gaussian_preserves_mean_and_reduces_white_noise_variance(self):
        rng = np.random.default_rng(3)
        noise = rng.normal(0.5, 0.2, (96, 96, 3)).astype(np.float32)
        out = baselines.gaussian(noise, sigma=2.0)
        self.assertAlmostEqual(float(out.mean()), float(noise.mean()), places=2)
        # white noise through a normalised Gaussian: variance falls by 1 / (4 pi sigma^2) = 1/50
        self.assertLess(out.std(), noise.std() * 0.25)

    def test_gaussian_impulse_response_is_normalised_and_symmetric(self):
        imp = np.zeros((31, 31, 1), np.float32)
        imp[15, 15, 0] = 1.0
        out = baselines.gaussian(imp, sigma=1.5)[..., 0]
        self.assertAlmostEqual(float(out.sum()), 1.0, places=5)
        np.testing.assert_allclose(out, out.T, atol=1e-7)
        np.testing.assert_allclose(out, out[::-1, ::-1], atol=1e-7)

    def test_every_method_denoises_the_edge_scene(self):
        clean, noisy, g = edge_scene()
        before = M.rmse(noisy, clean)
        for m in baselines.METHODS:
            out = baselines.denoise(m, noisy, g, baselines.PARAMS[m])
            self.assertEqual(out.shape, noisy.shape)
            self.assertTrue(np.isfinite(out).all(), m)
            self.assertLess(M.rmse(out, clean), before * 0.7, m)

    def test_guided_filters_keep_the_edge_that_gaussian_blurs(self):
        clean, noisy, g = edge_scene()
        seam = slice(W // 2 - 3, W // 2 + 3)
        err = {m: M.rmse(baselines.denoise(m, noisy, g, baselines.PARAMS[m])[:, seam], clean[:, seam]) for m in baselines.METHODS}
        self.assertLess(err["bilateral"], err["gaussian"] * 0.8, err)
        self.assertLess(err["atrous"], err["gaussian"] * 0.8, err)

    def test_guides_stop_energy_crossing_a_discontinuity(self):
        # A bright left half and a dark right half separated by a normal/depth edge: after filtering, the
        # halves keep their own means (a Gaussian would pull them together).
        clean, _, g = edge_scene()
        step = np.zeros((H, W, 3), np.float32)
        step[:, : W // 2] = 1.0
        for m in ("bilateral", "atrous"):
            out = baselines.denoise(m, step, g, baselines.PARAMS[m])
            self.assertGreater(out[:, W // 2 - 1].mean(), 0.97, m)
            self.assertLess(out[:, W // 2].mean(), 0.03, m)
        blur = baselines.denoise("gaussian", step, g, baselines.PARAMS["gaussian"])
        self.assertLess(blur[:, W // 2 - 1].mean(), 0.9)

    def test_atrous_demodulation_keeps_albedo_texture(self):
        # Irradiance is constant, albedo alternates: the filter must not smear the texture.
        rng = np.random.default_rng(4)
        albedo = np.where((np.arange(W)[None, :, None] // 2) % 2 == 0, 0.9, 0.2).astype(np.float32) * np.ones((H, W, 3), np.float32)
        img = (albedo * 0.8).astype(np.float32)
        g = {"albedo": albedo, "normal": np.tile(np.array([0, 0, 1], np.float32), (H, W, 1)), "depth": np.full((H, W), 3.0, np.float32)}
        out = baselines.denoise("atrous", img, g, baselines.PARAMS["atrous"])
        np.testing.assert_allclose(out, img, atol=1e-4)

    def test_tuned_parameters_keep_the_geometry_guides_active(self):
        for m, p in baselines.load_params().items():
            self.assertLessEqual(p.get("sigma_normal", 0.0), 0.6, m)
            self.assertLessEqual(p.get("sigma_depth", 0.0), 0.1, m)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            baselines.denoise("median", np.zeros((8, 8, 3), np.float32), {})

    def test_run_writes_the_layout_the_harness_reads(self):
        clean, noisy, g = edge_scene()
        with tempfile.TemporaryDirectory() as t:
            data, out = Path(t) / "data", Path(t) / "out"
            fd = data / "toy" / "0002"
            fd.mkdir(parents=True)
            lumen_exr.write_rgb(fd / "beauty_s0.exr", noisy)
            lumen_exr.write_rgb(fd / "beauty_s3.exr", noisy)
            lumen_exr.write_rgb(fd / "ref.exr", clean)
            lumen_exr.write_rgb(fd / "albedo.exr", g["albedo"])
            lumen_exr.write_rgb(fd / "normal.exr", g["normal"])
            lumen_exr.write_channel(fd / "depth.exr", g["depth"])
            counts = baselines.run(data, out, baselines.METHODS, None, None, None, None)
            self.assertEqual(counts, {m: 2 for m in baselines.METHODS})
            for m in baselines.METHODS:
                for k in (0, 3):
                    img = lumen_exr.read_rgb(out / m / "toy" / "0002" / f"denoised_s{k}.exr")
                    self.assertEqual(img.shape, noisy.shape)
                timing = json.loads((out / m / "toy" / "0002" / "timing.json").read_text())
                self.assertGreater(timing["median_ms"], 0)
                self.assertEqual(timing["seeds"], [0, 3])

    def test_list_frames_reads_both_manifest_styles(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for s in ("a", "b"):
                for f in range(3):
                    (root / s / f"{f:04d}").mkdir(parents=True)
            base = {"scenes": {"val": ["a"]}, "splits": {"val": [{"scene": "a", "frames": [1, 3]}]}}
            (root / "manifest.json").write_text(json.dumps({**base, "frames": {"a": 3, "b": 3}}))
            self.assertEqual([f for _, f, _ in lumen_data.list_frames(root, "val")], ["0001", "0002"])
            (root / "manifest.json").write_text(json.dumps({**base, "frames": {"a": ["0000", "0001", "0002"]}}))
            self.assertEqual([f for _, f, _ in lumen_data.list_frames(root, "val")], ["0001", "0002"])


if __name__ == "__main__":
    unittest.main()
