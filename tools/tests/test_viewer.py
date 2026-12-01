"""End-to-end test of viewer/index.html in headless Chrome (skipped when Playwright or Chrome is missing).

    python -m unittest discover -s tools/tests -v

Set LUMEN_CHROME to a Chrome/Chromium binary if it is not on PATH. The test opens a synthetic dataset, a method
output folder and an evaluation.csv through the page's folder input, then checks the EXR decoder (uncompressed and
ZIP, against the NumPy reader), the metrics, the three view modes, zoom, and frame stepping.
"""

import base64
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent.parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
import evaluate as E  # noqa: E402
import lumen_exr  # noqa: E402
import lumen_metrics as M  # noqa: E402

try:
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover
    sync_playwright = None

CHROME = os.environ.get("LUMEN_CHROME") or next((p for p in map(shutil.which, ("google-chrome", "chromium", "chromium-browser", "chrome")) if p), None)
H = W = 32


def write_zip_exr(path: Path, rgb: np.ndarray, compression: int = 3, ptype: int = 1) -> None:
    """Minimal OpenEXR writer for ZIP (16 lines/block) or ZIPS (1 line/block), HALF or FLOAT, channels B, G, R."""
    h, w, _ = rgb.shape
    lines = 16 if compression == 3 else 1
    dt = np.float16 if ptype == 1 else np.float32
    hdr = b"\x76\x2f\x31\x01" + struct.pack("<I", 2)

    def attr(name, typ, data):
        return name.encode() + b"\0" + typ.encode() + b"\0" + struct.pack("<i", len(data)) + data

    chans = b"".join(n.encode() + b"\0" + struct.pack("<iBBBBii", ptype, 0, 0, 0, 0, 1, 1) for n in "BGR") + b"\0"
    hdr += attr("channels", "chlist", chans) + attr("compression", "compression", bytes([compression]))
    hdr += attr("dataWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1)) + attr("displayWindow", "box2i", struct.pack("<iiii", 0, 0, w - 1, h - 1))
    hdr += attr("lineOrder", "lineOrder", b"\0") + attr("pixelAspectRatio", "float", struct.pack("<f", 1)) + attr("screenWindowCenter", "v2f", struct.pack("<ff", 0, 0))
    hdr += attr("screenWindowWidth", "float", struct.pack("<f", 1)) + b"\0"
    chunks = []
    for y in range(0, h, lines):
        raw = b"".join(b"".join(rgb[yy, :, "BGR".index(c) if False else {"R": 0, "G": 1, "B": 2}[c]].astype(dt).tobytes() for c in "BGR")
                       for yy in range(y, min(y + lines, h)))
        a = np.frombuffer(raw, np.uint8)
        n = len(a)
        half = (n + 1) // 2
        tmp = np.empty(n, np.uint8)  # reorder: even bytes first, odd bytes second
        tmp[:half], tmp[half:] = a[0::2], a[1::2]
        pred = np.empty(n, np.uint8)  # delta predictor
        pred[0] = tmp[0]
        pred[1:] = ((tmp[1:].astype(np.int16) - tmp[:-1].astype(np.int16) + 128 + 256) % 256).astype(np.uint8)
        comp = zlib.compress(pred.tobytes())
        if len(comp) >= n:  # per the format, a block that does not shrink is stored as-is
            comp = raw
        chunks.append(struct.pack("<ii", y, len(comp)) + comp)
    off = len(hdr) + 8 * len(chunks)
    table = b""
    for c in chunks:
        table += struct.pack("<Q", off)
        off += len(c)
    path.write_bytes(hdr + table + b"".join(chunks))


def build_dataset(root: Path):
    rng = np.random.default_rng(5)
    data = root / "data"
    meth = root / "methods" / "half"
    for f in range(3):
        name = f"{f:04d}"
        d = data / "toy" / name
        d.mkdir(parents=True)
        ref = np.clip(np.linspace(0.05, 1.5, W)[None, :, None] * np.ones((H, W, 3)) * (1 + 0.2 * f), 0, None).astype(np.float32)
        lumen_exr.write_rgb(d / "ref.exr", ref)
        lumen_exr.write_rgb(d / "beauty_s0.exr", (ref + rng.normal(0, 0.2, ref.shape)).clip(0, None).astype(np.float32))
        lumen_exr.write_rgb(d / "albedo.exr", np.full((H, W, 3), 0.5, np.float32))
        lumen_exr.write_rgb(d / "normal.exr", np.tile(np.array([0, 0, 1], np.float32), (H, W, 1)))
        lumen_exr.write_channel(d / "depth.exr", np.full((H, W), 3.0, np.float32))
        o = meth / "toy" / name
        o.mkdir(parents=True)
        noisy = lumen_exr.read_rgb(d / "beauty_s0.exr")
        lumen_exr.write_rgb(o / "denoised_s0.exr", (ref + 0.4 * (noisy - ref)).astype(np.float32))
    # flat-colour scene for pixel-exact view tests
    for f in range(2):
        d = data / "flat" / f"{f:04d}"
        d.mkdir(parents=True)
        lumen_exr.write_rgb(d / "ref.exr", np.full((H, W, 3), 0.5, np.float32))
        lumen_exr.write_rgb(d / "beauty_s0.exr", np.full((H, W, 3), 0.1, np.float32))
        o = meth / "flat" / f"{f:04d}"
        o.mkdir(parents=True)
        lumen_exr.write_rgb(o / "denoised_s0.exr", np.full((H, W, 3), 0.9, np.float32))
    rows = E.evaluate(data, {"half": meth}, None, None, None, None, True)
    ev = root / "eval"
    ev.mkdir()
    E.write_csv(ev / "evaluation.csv", rows)
    return data, meth


@unittest.skipUnless(sync_playwright and CHROME, "needs Playwright and a Chrome binary")
class ViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name) / "results"
        cls.root.mkdir()
        cls.data, cls.meth = build_dataset(cls.root)
        cls.pw = sync_playwright().start()
        cls.browser = cls.pw.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        cls.page = cls.browser.new_page(viewport={"width": 1400, "height": 800})
        cls.errors = []
        cls.page.on("pageerror", lambda e: cls.errors.append(str(e)))
        cls.page.on("console", lambda m: cls.errors.append(m.text) if m.type == "error" else None)
        cls.page.goto((REPO / "viewer" / "index.html").as_uri())
        cls.page.set_input_files("#picker", str(cls.root))
        cls.page.wait_for_function("window.lumenViewer.S.scenes.size === 2 && window.lumenViewer.S.csvRows > 0", timeout=20000)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        cls.tmp.cleanup()

    def ev(self, js, arg=None):
        return self.page.evaluate(js, arg)

    def test_00_opens_dataset_methods_and_csv_without_errors(self):
        s = self.ev("({scenes:[...lumenViewer.S.scenes.keys()].sort(), methods:[...lumenViewer.S.methods], csv:lumenViewer.S.csvRows, "
                    "frames:[...lumenViewer.S.scenes.get('toy')].sort()})")
        self.assertEqual(s["scenes"], ["flat", "toy"])
        self.assertEqual(s["methods"], ["half"])
        self.assertEqual(s["frames"], ["0000", "0001", "0002"])
        self.assertGreater(s["csv"], 0)
        self.assertIn("2 scenes", self.page.inner_text("#status"))
        self.assertEqual(self.errors, [])

    def test_decoder_matches_the_numpy_reader(self):
        got = self.ev("async()=>{const i=await lumenViewer.getImage('ref','toy','0001'); return {w:i.w,h:i.h,rgb:Array.from(i.rgb)}}")
        want = lumen_exr.read_rgb(self.data / "toy" / "0001" / "ref.exr")
        self.assertEqual((got["w"], got["h"]), (W, H))
        np.testing.assert_array_equal(np.array(got["rgb"], np.float32).reshape(H, W, 3), want)

    def test_decoder_reads_zip_and_zips_half_and_float(self):
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[0:37, 0:21]
        images = {"noise": rng.random((37, 21, 3)).astype(np.float32) * 4,           # incompressible: stored raw per the format
                  "smooth": np.stack([xx / 21.0, yy / 37.0, 0.25 + 0 * xx], -1).astype(np.float32)}  # compressible: real zlib blocks
        for kind, img in images.items():
            for comp, ptype in ((3, 1), (2, 1), (3, 2), (2, 2)):
                p = Path(self.tmp.name) / f"z_{kind}_{comp}{ptype}.exr"
                write_zip_exr(p, img, comp, ptype)
                if kind == "smooth":
                    self.assertLess(p.stat().st_size, img.size * (2 if ptype == 1 else 4) * 0.8, "test image must exercise the zlib path")
                b64 = base64.b64encode(p.read_bytes()).decode()
                got = self.ev("async b=>{const u=Uint8Array.from(atob(b),c=>c.charCodeAt(0)); const i=await lumenViewer.decodeEXR(u.buffer); return {w:i.w,h:i.h,rgb:Array.from(i.rgb)}}", b64)
                want = img.astype(np.float16).astype(np.float32) if ptype == 1 else img
                self.assertEqual((got["w"], got["h"]), (21, 37), (kind, comp, ptype))
                np.testing.assert_array_equal(np.array(got["rgb"], np.float32).reshape(37, 21, 3), want, err_msg=str((kind, comp, ptype)))

    def test_unsupported_compression_gives_a_clear_error(self):
        p = Path(self.tmp.name) / "z4.exr"
        write_zip_exr(p, np.zeros((4, 4, 3), np.float32), 3, 1)
        raw = bytearray(p.read_bytes())
        i = raw.index(b"compression\0compression\0") + len(b"compression\0compression\0") + 4
        raw[i] = 4  # PXR24
        msg = self.ev("async b=>{try{await lumenViewer.decodeEXR(Uint8Array.from(atob(b),c=>c.charCodeAt(0)).buffer);return ''}catch(e){return e.message}}", base64.b64encode(bytes(raw)).decode())
        self.assertIn("compression 4 is not supported", msg)

    def test_metrics_match_the_python_definition(self):
        got = self.ev("async()=>{const a=await lumenViewer.getImage('noisy','toy','0002'), r=await lumenViewer.getImage('ref','toy','0002'); return lumenViewer.metricsVs(a,r)}")
        d = self.data / "toy" / "0002"
        want = M.image_metrics(lumen_exr.read_rgb(d / "beauty_s0.exr"), lumen_exr.read_rgb(d / "ref.exr"))
        self.assertAlmostEqual(got["psnr_gamma"], want["psnr_gamma"], places=3)
        self.assertAlmostEqual(got["rmse_linear"], want["rmse_linear"], places=5)
        self.assertAlmostEqual(got["psnr_linear"], want["psnr_linear"], places=3)

    def _pixel(self, canvas_index, fx, fy):
        return self.ev("""([i,fx,fy])=>{const c=document.querySelectorAll('#panels canvas')[i]; const x=Math.floor(c.width*fx), y=Math.floor(c.height*fy);
            return Array.from(c.getContext('2d').getImageData(x,y,1,1).data)}""", [canvas_index, fx, fy])

    def test_view_modes_show_the_right_source(self):
        self.ev("()=>{const S=lumenViewer.S; S.scene='flat'; S.fi=0; S.frames=['0000','0001']; S.view=null; S.slots=['noisy','m:half','ref']; S.tonemap='gamma22'; S.exposure=0}")
        n, m, r = round(0.1 ** (1 / 2.2) * 255), round(0.9 ** (1 / 2.2) * 255), round(0.5 ** (1 / 2.2) * 255)
        self.ev("()=>lumenViewer.setMode('side')")
        self.page.wait_for_function("document.querySelectorAll('#panels canvas').length===3 && lumenViewer.S.shown.length===3")
        for i, want in enumerate((n, m, r)):
            self.assertAlmostEqual(self._pixel(i, 0.5, 0.5)[0], want, delta=2, msg=f"side-by-side panel {i}")
        self.ev("()=>lumenViewer.setMode('split')")
        self.page.wait_for_function("document.querySelectorAll('#panels canvas').length===1 && lumenViewer.S.shown.length===2")
        # image is a centred square of side ~0.98*min(w,h); sample a quarter of that either side of the centre
        w, h = self.ev("()=>{const c=document.querySelector('#panels canvas'); return [c.width,c.height]}")
        side = 0.98 * min(w, h)
        left = self._pixel(0, (w / 2 - side / 4) / w, 0.5)[0]
        right = self._pixel(0, (w / 2 + side / 4) / w, 0.5)[0]
        self.assertAlmostEqual(left, n, delta=2)
        self.assertAlmostEqual(right, m, delta=2)
        self.ev("()=>lumenViewer.setMode('single')")
        self.page.wait_for_function("lumenViewer.S.shown.length===1")
        self.assertAlmostEqual(self._pixel(0, 0.5, 0.5)[0], n, delta=2)

    def test_exposure_and_tonemap_change_the_picture(self):
        self.ev("()=>{const S=lumenViewer.S; S.scene='flat'; S.frames=['0000','0001']; S.slots=['noisy','m:half','ref']; S.view=null; S.exposure=0; S.tonemap='gamma22'}")
        self.ev("()=>lumenViewer.setMode('single')")
        self.page.wait_for_function("lumenViewer.S.shown.length===1")
        base = self._pixel(0, 0.5, 0.5)[0]
        self.page.fill("#exposure", "2")
        self.page.dispatch_event("#exposure", "input")
        self.page.wait_for_timeout(100)
        self.assertAlmostEqual(self._pixel(0, 0.5, 0.5)[0], round(min(1.0, 0.4) ** (1 / 2.2) * 255), delta=2)  # 0.1 * 2^2
        self.assertGreater(self._pixel(0, 0.5, 0.5)[0], base)
        self.page.select_option("#tonemap", "linear")
        self.page.wait_for_timeout(100)
        self.assertAlmostEqual(self._pixel(0, 0.5, 0.5)[0], round(0.4 * 255), delta=2)
        self.page.fill("#exposure", "0")
        self.page.dispatch_event("#exposure", "input")
        self.page.select_option("#tonemap", "gamma22")

    def test_zoom_pan_and_frame_stepping(self):
        self.ev("()=>{const S=lumenViewer.S; S.scene='toy'; S.frames=['0000','0001','0002']; S.fi=0; S.view=null; S.slots=['noisy','m:half','ref']}")
        self.ev("()=>lumenViewer.setMode('single')")
        self.page.wait_for_function("lumenViewer.S.shown.length===1")
        box = self.page.locator("#panels canvas").bounding_box()
        self.page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        self.page.mouse.wheel(0, -600)
        self.page.wait_for_function("lumenViewer.S.view && lumenViewer.S.view.z > 1")
        z = self.ev("()=>lumenViewer.S.view.z")
        cx0 = self.ev("()=>lumenViewer.S.view.cx")
        self.page.mouse.down()
        self.page.mouse.move(box["x"] + box["width"] / 2 + 60, box["y"] + box["height"] / 2)
        self.page.mouse.up()
        self.assertLess(self.ev("()=>lumenViewer.S.view.cx"), cx0)  # dragging right moves the view left
        self.page.click("#fit")
        self.assertIsNone(self.ev("()=>lumenViewer.S.view"))
        self.assertGreater(z, 1)
        self.page.keyboard.press("ArrowRight")
        self.page.wait_for_function("lumenViewer.S.fi===1")
        self.assertIn("frame 0001", self.page.inner_text("#frameLabel"))
        self.page.keyboard.press("ArrowLeft")
        self.page.keyboard.press("ArrowLeft")  # wraps to the last frame
        self.page.wait_for_function("lumenViewer.S.fi===2")

    def test_psnr_chart_and_overlay_data(self):
        self.ev("()=>{const S=lumenViewer.S; S.scene='toy'; S.frames=['0000','0001','0002']; S.fi=0; S.slots=['noisy','m:half','ref']}")
        self.ev("()=>lumenViewer.setMode('side')")
        self.page.wait_for_function("lumenViewer.S.shown.length===3")
        self.page.click("#psnrAll")
        self.page.wait_for_function("lumenViewer.S.chartData && lumenViewer.S.chartData.series.length===2", timeout=20000)
        series = self.ev("()=>lumenViewer.S.chartData.series.map(s=>({name:s.name,values:s.values}))")
        self.assertEqual(len(series[0]["values"]), 3)
        # denoised (0.4 x noise) must beat the noisy render in every frame
        for a, b in zip(series[0]["values"], series[1]["values"]):
            self.assertGreater(b, a)
        # the CSV row for the same image carries the same gamma PSNR as the live computation
        m = self.ev("()=>{const k='toy|0000|noisy|0'; return lumenViewer.S.metrics.get(k)}")
        self.assertAlmostEqual(m["psnr_gamma"], m["csv_psnr_gamma"], places=2)


if __name__ == "__main__":
    unittest.main()
