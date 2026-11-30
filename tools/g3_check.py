#!/usr/bin/env python3
"""Gate G3 freeze checks (#34, PDD §9): the automatable part of the checklist.

    python tools/g3_check.py                 # all checks, including a clean-clone build (several minutes)
    python tools/g3_check.py --skip-build    # quick checks only

Checks:
  1. clean clone builds and every ctest suite passes (PDD §10: "builds from a clean clone")
  2. every logged result CSV names a commit that exists in git and was not dirty (NFR-6)
  3. every golden case has a golden image (§12 regression)
  4. every module directory has a README and the top-level docs exist (NFR-5)

Writes a markdown report to stdout (and to --report if given). The manual items
(results frozen, report numbers traced to CSVs, demo rehearsed) are listed in
docs/G3_FREEZE_CHECKLIST.md.

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODULES = ["src/lumen/core", "src/lumen/scene", "src/lumen/bvh", "src/lumen/io", "src/lumen/render", "src/lumen/gpu",
           "apps", "tools", "tests"]
DOCS = ["README.md", "ENVIRONMENT.md", "docs/RENDERER.md", "docs/DATASET.md", "docs/GPU_PERFORMANCE.md",
        "docs/G3_FREEZE_CHECKLIST.md", "docs/DEMO.md", "docs/DATASET_V1.md"]


def run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr)


def check_clean_clone(generator: str) -> tuple[bool, str]:
    tmp = Path(tempfile.mkdtemp(prefix="lumen_g3_"))
    try:
        code, out = run(["git", "clone", "--quiet", "--no-hardlinks", str(REPO), str(tmp / "src")], REPO)
        if code:
            return False, "git clone failed: " + out[-400:]
        head = run(["git", "rev-parse", "HEAD"], REPO)[1].strip()
        run(["git", "checkout", "--quiet", head], tmp / "src")
        steps = [["cmake", "-S", ".", "-B", "build", "-G", generator],
                 ["cmake", "--build", "build"],
                 ["ctest", "--test-dir", "build", "--output-on-failure"]]
        for cmd in steps:
            code, out = run(cmd, tmp / "src")
            if code:
                return False, f"`{' '.join(cmd)}` failed:\n```\n{out[-1500:]}\n```"
        m = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", out)
        return True, f"clean clone of {head[:12]} built; {m.group(0) if m else 'ctest passed'}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_results() -> tuple[bool, list[str]]:
    problems, count = [], 0
    for path in sorted((REPO / "results").rglob("*.csv")):
        if path.name == "latest.csv" or "raw" in path.parts:
            continue
        with path.open() as f:
            rows = list(csv.DictReader(f))
        count += 1
        if not rows or "commit" not in rows[0]:
            problems.append(f"{path.relative_to(REPO)}: no commit column")
            continue
        commit = rows[0]["commit"]
        if run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], REPO)[0]:
            problems.append(f"{path.relative_to(REPO)}: commit {commit[:12]} not in this repository")
        if any(r.get("dirty") == "True" for r in rows):
            problems.append(f"{path.relative_to(REPO)}: measured on a dirty tree")
    return not problems, problems + [f"{count} result CSV(s) checked"]


def check_goldens() -> tuple[bool, list[str]]:
    text = (REPO / "tests" / "golden_cases.h").read_text()
    names = re.findall(r'\{"(\w+)", "\w+",', text)
    missing = [n for n in names if not (REPO / "tests" / "golden" / f"{n}.exr").exists()]
    return not missing and bool(names), [f"{len(names)} golden case(s)"] + [f"missing tests/golden/{n}.exr" for n in missing]


def check_docs() -> tuple[bool, list[str]]:
    missing = [m + "/README.md" for m in MODULES if not (REPO / m / "README.md").exists()]
    missing += [d for d in DOCS if not (REPO / d).exists()]
    return not missing, missing or ["all module READMEs and docs present"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--generator", default="Ninja")
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()

    lines = ["# Gate G3 automated checks", ""]
    ok_all = True

    def section(title: str, ok: bool, details: list[str] | str) -> None:
        nonlocal ok_all
        ok_all &= ok
        lines.append(f"- [{'x' if ok else ' '}] **{title}**")
        for d in ([details] if isinstance(details, str) else details):
            lines.append(f"  - {d}")

    if args.skip_build:
        lines.append("- [ ] **Clean-clone build and tests**: skipped (--skip-build)")
        ok_all = False
    else:
        ok, msg = check_clean_clone(args.generator)
        section("Clean-clone build and tests", ok, msg)
    section("Result CSVs trace to clean commits", *check_results())
    section("Golden images present", *check_goldens())
    section("Module READMEs and docs", *check_docs())
    lines += ["", "**All automated G3 checks pass.**" if ok_all else "**Some checks did not pass.**", ""]
    report = "\n".join(lines)
    print(report)
    if args.report:
        args.report.write_text(report)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
