"""Tests for tools/lumen_exr.py, including C++ <-> Python round trips.

    python -m unittest discover -s tools/tests -v

The cross-language tests need the lumen_exr binary; ctest passes its
directory in LUMEN_BIN_DIR (they are skipped otherwise).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lumen_exr  # noqa: E402


def pattern(w: int, h: int, c: int) -> np.ndarray:
    """Same pattern as apps/lumen_exr.cpp: multiples of 0.25, exact in half precision."""
    y, x = np.mgrid[0:h, 0:w]
    return ((x * 7 + y * 13 + c * 31) % 101) / 4.0 - 10.0


def find_tool(name: str) -> str | None:
    bin_dir = os.environ.get("LUMEN_BIN_DIR")
    if not bin_dir:
        return None
    for cand in (Path(bin_dir) / name, Path(bin_dir) / f"{name}.exe"):
        if cand.exists():
            return str(cand)
    return None


class ExrTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="lumen_exr_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_python_round_trip(self):
        rng = np.random.default_rng(1)
        rgb = rng.normal(size=(19, 31, 3)).astype(np.float32) * 10
        rgb[0, 0, 0] = 1e6  # clamped to the half range, never Inf
        p = self.tmp / "rgb.exr"
        lumen_exr.write_rgb(p, rgb, {"lumenScene": "test"})
        back, attrs = lumen_exr.read_exr(p, with_attributes=True)
        self.assertEqual(attrs["lumenScene"], "test")
        expect = np.clip(rgb, -lumen_exr.HALF_MAX, lumen_exr.HALF_MAX).astype(np.float16).astype(np.float32)
        np.testing.assert_array_equal(lumen_exr.read_rgb(p), expect)
        self.assertEqual(sorted(back), ["B", "G", "R"])
        self.assertTrue(np.isfinite(back["R"]).all())

    def test_single_channel(self):
        z = np.linspace(0, 5, 12 * 7, dtype=np.float32).reshape(7, 12)
        p = self.tmp / "depth.exr"
        lumen_exr.write_channel(p, z, "Z")
        np.testing.assert_array_equal(lumen_exr.read_channel(p), z.astype(np.float16).astype(np.float32))
        with self.assertRaises(lumen_exr.ExrError):
            lumen_exr.read_channel(p, "Y")

    def test_rejects_non_exr(self):
        p = self.tmp / "bad.exr"
        p.write_bytes(b"not an exr")
        with self.assertRaises(lumen_exr.ExrError):
            lumen_exr.read_exr(p)

    def test_cpp_writes_python_reads(self):
        tool = find_tool("lumen_exr")
        if not tool:
            self.skipTest("LUMEN_BIN_DIR not set")
        p = self.tmp / "cpp_pattern.exr"
        subprocess.run([tool, "pattern", str(p), "45", "29"], check=True, capture_output=True)
        ch, attrs = lumen_exr.read_exr(p, with_attributes=True)
        self.assertEqual(attrs.get("lumenTest"), "pattern")
        for c, name in enumerate("RGBZ"):
            np.testing.assert_array_equal(ch[name], pattern(45, 29, c))

    def test_python_writes_cpp_reads(self):
        tool = find_tool("lumen_exr")
        if not tool:
            self.skipTest("LUMEN_BIN_DIR not set")
        p = self.tmp / "py_pattern.exr"
        lumen_exr.write_exr(p, {name: pattern(33, 17, c) for c, name in enumerate("RGBZ")})
        r = subprocess.run([tool, "check-pattern", str(p)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_renderer_output_is_readable(self):
        tool = find_tool("lumen_render")
        if not tool:
            self.skipTest("LUMEN_BIN_DIR not set")
        out = self.tmp / "render"
        subprocess.run([tool, "--scene", "s1_cornell", "--res", "24x16", "--spp", "2", "--out-dir", str(out)],
                       check=True, capture_output=True)
        beauty = lumen_exr.read_rgb(out / "beauty.exr")
        normal = lumen_exr.read_rgb(out / "normal.exr")
        depth = lumen_exr.read_channel(out / "depth.exr", "Z")
        self.assertEqual(beauty.shape, (16, 24, 3))
        self.assertTrue(np.isfinite(beauty).all() and (beauty >= 0).all())
        self.assertLessEqual(np.abs(normal).max(), 1.0)
        self.assertGreaterEqual(depth.min(), 0.0)


if __name__ == "__main__":
    unittest.main()
