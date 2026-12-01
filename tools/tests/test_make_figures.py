"""Tests for tools/make_figures.py and tools/svgplot.py (issue #37).

    python -m unittest discover -s tools/tests -v

Exact-value tests use small CSVs written to a temporary results/ folder; the real results/ is only checked for
structure (it changes whenever someone re-runs a benchmark).
"""

import csv
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
import make_figures  # noqa: E402
import svgplot  # noqa: E402

REPO = TOOLS.parent
PROV = {"date": "20260101-000000", "commit": "abcdef0123456789", "dirty": "False", "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "driver": "610.74", "cuda_toolkit": "13.5.37", "cpu": "x", "logical_cores": "8", "os": "Windows"}


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def sweep_row(backend, scene, tris, res, spp, mrays, skipped=False):
    return {**PROV, "experiment": "sweep", "backend": backend, "scene": scene, "triangles": tris, "resolution": res, "spp": spp,
            "skipped": str(skipped), "mrays_per_s": mrays}


def e4_row(tris, hb, hr, gb, gr):
    return {**PROV, "experiment": "e4", "triangles": tris, "host_bvh_ns_per_ray": hb, "host_brute_ns_per_ray": hr,
            "gpu_bvh_ns_per_ray": gb, "gpu_brute_ns_per_ray": gr}


def e3_row(backend, ms, mrays, note=""):
    return {**PROV, "experiment": "e3", "scene": "s2_mirror_glass", "backend": backend, "width": 512, "height": 512, "spp": 64,
            "repeats": 3, "ms_median": ms, "mrays_per_s": mrays, "note": note}


def synthetic_results(root: Path) -> None:
    bench = []
    for res, g, h in ((128, 100, 10), (256, 200, 10), (512, 400, 10), (1024, 800, 10)):
        bench += [sweep_row("gpu", "s1_cornell", 10, res, 1, g), sweep_row("host", "s1_cornell", 10, res, 1, h)]
    bench += [sweep_row("gpu", "s1_cornell", 10, 1024, 1, 5, skipped=True)]            # skipped cell: ignored
    for t, g, h in ((1000, 600, 4), (10000, 150, 2), (100000, 100, 1), (1000000, 40, 0.5)):
        bench += [sweep_row("gpu", "s3_triangles", t, 512, 1, g), sweep_row("host", "s3_triangles", t, 512, 1, h)]
    write(root / "bench" / "latest.csv", bench)
    write(root / "e4" / "latest.csv", [e4_row(1000, 500, 10000, 5, 50), e4_row(100000, 3000, 3000000, 30, 3000),
                                       e4_row(1000000, 9000, -1.0, 40, -1.0)])
    write(root / "e3" / "latest.csv", [e3_row("gpu", 10, 4000), e3_row("cpu_1_thread", 4000, 10),
                                       e3_row("cpu_all_threads", "", "", "pending the multithreaded CPU back end (#10)")])


class ComputationTest(unittest.TestCase):
    def test_skipped_cells_have_no_number(self):
        cells = make_figures.sweep_cells([sweep_row("gpu", "a", 0, 128, 1, 10), sweep_row("host", "a", 0, 128, 1, 0, skipped=True)])
        self.assertEqual(cells, {("a", 0, 128, 1): {"gpu": 10.0}})

    def test_rq1_series_is_gpu_over_host_where_both_ran(self):
        rows = [sweep_row("gpu", "s1_cornell", 10, 128, 1, 90), sweep_row("host", "s1_cornell", 10, 128, 1, 9),
                sweep_row("gpu", "s1_cornell", 10, 256, 1, 50)]                           # no host cell at 256: no point
        (s,) = make_figures.rq1_series(rows)
        self.assertEqual(s["points"], [(128.0, 10.0)])

    def test_e4_drops_runs_that_were_not_made(self):
        rows = [{"triangles": "1000", "k": "5"}, {"triangles": "1000000", "k": "-1.0"}]
        self.assertEqual(make_figures.e4_points(rows, "k"), [(1000.0, 5.0)])

    def test_bvh_speedup_is_brute_over_bvh(self):
        rows = [e4_row(1000, 500, 10000, 5, 50), e4_row(1000000, 9000, -1.0, 40, -1.0)]
        sp = make_figures.bvh_speedups(rows)
        self.assertEqual(sp["CPU"], [(1000.0, 20.0)])
        self.assertEqual(sp["GPU"], [(1000.0, 10.0)])

    def test_provenance_names_the_run_and_flags_a_development_gpu(self):
        text = make_figures.provenance([PROV], "results/x/latest.csv")
        for part in ("results/x/latest.csv", "abcdef01", "20260101-000000", "RTX 4060", "610.74", "13.5.37"):
            self.assertIn(part, text)
        self.assertIn("not the PDD target", text)
        target = make_figures.provenance([{**PROV, "gpu": "NVIDIA GeForce RTX 4070 Ti SUPER"}], "x")
        self.assertNotIn("not the PDD target", target)


class SvgTest(unittest.TestCase):
    def check_svg(self, path: Path) -> ET.Element:
        root = ET.fromstring(path.read_text(encoding="utf-8"))
        self.assertTrue(root.tag.endswith("svg"))
        return root

    def test_line_chart_has_legend_tooltips_and_an_accessible_name(self):
        series = [{"name": "A", "slot": 1, "points": [(1.0, 1.0), (2.0, 4.0)]}, {"name": "B", "slot": 2, "points": [(1.0, 2.0), (2.0, 3.0)]}]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "c.svg"
            svgplot.line_chart(p, "T", "sub", series, xlabel="x", ylabel="y", xticks=[(1.0, "1"), (2.0, "2")],
                               yticks=[(0.0, "0"), (5.0, "5")], footer="source")
            root = self.check_svg(p)
            text = p.read_text(encoding="utf-8")
            ns = "{http://www.w3.org/2000/svg}"
            self.assertEqual(len(root.findall(f".//{ns}title")), 1 + 4)       # the figure plus one tooltip per point
            self.assertIn('role="img"', text)
            self.assertEqual(text.count('class="line l'), 2)
            self.assertIn("prefers-color-scheme: dark", text)                  # dark colours embedded

    def test_single_series_gets_no_legend_and_colliding_end_labels_are_skipped_not_nudged(self):
        with tempfile.TemporaryDirectory() as t:
            one = Path(t) / "one.svg"
            svgplot.line_chart(one, "T", "s", [{"name": "ONLYSERIES", "slot": 1, "points": [(1.0, 1.0), (2.0, 2.0)]}], xlabel="x",
                               ylabel="y", xticks=[(1.0, "1"), (2.0, "2")], yticks=[(0.0, "0"), (3.0, "3")])
            self.assertEqual(one.read_text().count("ONLYSERIES"), 2)           # tooltips only (one per point), no legend text
            two = Path(t) / "two.svg"
            pts = lambda y: [(1.0, y), (2.0, y)]  # noqa: E731
            svgplot.line_chart(two, "T", "s", [{"name": "P", "slot": 1, "points": pts(1.0)}, {"name": "Q", "slot": 2, "points": pts(1.01)}],
                               xlabel="x", ylabel="y", xticks=[(1.0, "1"), (2.0, "2")], yticks=[(0.0, "0"), (3.0, "3")])
            self.assertEqual(two.read_text().count('font-size="12" font-weight="600"'), 1)  # only one of the two end labels

    def test_text_is_escaped(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "e.svg"
            svgplot.stat_tile(p, "a < b & c", "5x", ["line <1>"], footer="f & g")
            self.check_svg(p)


class EndToEndTest(unittest.TestCase):
    def run_cli(self, results: Path, out: Path):
        return subprocess.run([sys.executable, str(TOOLS / "make_figures.py"), "--results", str(results), "--out", str(out)],
                              capture_output=True, text=True)

    def test_synthetic_results_give_exact_numbers_in_the_tables(self):
        with tempfile.TemporaryDirectory() as t:
            results, out = Path(t) / "results", Path(t) / "out"
            synthetic_results(results)
            proc = self.run_cli(results, out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            for name in ("rq1_speedup_vs_resolution", "rq1_headline", "rq2_time_per_ray", "rq2_bvh_speedup", "rq2_render_throughput"):
                ET.fromstring((out / f"{name}.svg").read_text(encoding="utf-8"))
            md = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("| S1 Cornell box | 10x | 20x | 40x | 80x |", md)             # 100/10, 200/10, ...
            self.assertIn("| gpu | 10.0 | 4,000.0 | 400.0x |", md)                       # E3 headline
            self.assertIn("| 100,000 | 3,000.0 | 3,000,000.0 | 30.0 | 3,000.0 | 1,000x | 100x |", md)
            self.assertIn("not run", md)                                                # brute force at 1M
            self.assertIn("met on both", md)                                            # M4 evaluated from the data
            self.assertIn("RQ1, all-thread CPU back end", md)                           # the pending E3 row is reported, not drawn
            self.assertIn("RQ4 effective speedup: no results/e7 yet", md)
            self.assertIn("development laptop", md)

    def test_regeneration_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as t:
            results = Path(t) / "results"
            synthetic_results(results)
            a, b = Path(t) / "a", Path(t) / "b"
            self.assertEqual(self.run_cli(results, a).returncode, 0)
            self.assertEqual(self.run_cli(results, b).returncode, 0)
            self.assertEqual(sorted(p.name for p in a.iterdir()), sorted(p.name for p in b.iterdir()))
            for p in a.iterdir():
                self.assertEqual(p.read_bytes(), (b / p.name).read_bytes(), p.name)

    def test_missing_results_do_not_crash_and_are_listed_as_not_measured(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out"
            proc = self.run_cli(Path(t) / "empty", out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("Not measured yet", (out / "README.md").read_text())
            self.assertEqual(list(out.glob("*.svg")), [])

    def e7_rows(self, root: Path, **h6):
        write(root / "e7" / "psnr_latest.csv", [{**PROV, "spp": s, "psnr_gamma": p} for s, p in
                                                 ((1, 16.0), (2, 18.0), (4, 20.0), (8, 22.0))])
        base = {**PROV, "denoiser": "unet", "metric": "psnr_gamma", "denoised_psnr": 21.0, "n_discrete": 8,
                "n_is_lower_bound": "False", "effective_speedup": 3.2, "denoise_ms": 4.0, "t1spp_ms_median": 1.5, "h6_valid": "True"}
        write(root / "e7" / "h6_latest.csv", [{**base, **h6}])

    def test_rq4_is_drawn_only_for_a_result_valid_on_the_target_gpu(self):
        with tempfile.TemporaryDirectory() as t:
            results = Path(t) / "results"
            synthetic_results(results)
            self.e7_rows(results)
            out = Path(t) / "out"
            self.assertEqual(self.run_cli(results, out).returncode, 0)
            svg = (out / "rq4_effective_speedup.svg").read_text(encoding="utf-8")
            self.assertIn("3.20x", svg)
            self.assertIn("N = 8", svg)
            for i, (bad, why) in enumerate((({"h6_valid": "False"}, "not valid for H6"), ({"denoiser": "skipped"}, "no denoiser"))):
                shutil_out = Path(t) / f"out_bad{i}"  # not derived from `why`: "no " ends in a space, invalid on Windows
                self.e7_rows(results, **bad)
                self.assertEqual(self.run_cli(results, shutil_out).returncode, 0)
                self.assertFalse((shutil_out / "rq4_effective_speedup.svg").exists(), why)
                self.assertIn(why, (shutil_out / "README.md").read_text())

    def test_the_committed_results_produce_valid_figures(self):
        if not (REPO / "results" / "bench" / "latest.csv").is_file():
            self.skipTest("no results/bench yet")
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out"
            proc = self.run_cli(REPO / "results", out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            svgs = sorted(out.glob("*.svg"))
            self.assertTrue(svgs)
            for p in svgs:
                ET.fromstring(p.read_text(encoding="utf-8"))
                self.assertIn("commit", p.read_text(encoding="utf-8"))               # NFR-6 footer on every figure


if __name__ == "__main__":
    unittest.main()
