#!/usr/bin/env python3
"""Regenerate the golden images in tests/golden/ (#34).

    python tools/update_goldens.py [--bin-dir build/tests]

Run this only when a change is *meant* to move the reference images, and
explain why in the PR (PDD §12). The script re-renders every golden case with
the host renderer and shows which files changed.

Standard library only.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin-dir", type=Path, default=REPO / "build" / "tests")
    args = ap.parse_args()
    exe = next((p for p in (args.bin_dir / "lumen_tests.exe", args.bin_dir / "lumen_tests") if p.exists()), None)
    if not exe:
        raise SystemExit(f"lumen_tests not found in {args.bin_dir}; build first")
    env = dict(os.environ, LUMEN_UPDATE_GOLDENS="1")
    r = subprocess.run([str(exe), "golden."], env=env, capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr)
        return r.returncode
    diff = subprocess.run(["git", "status", "--short", "--", "tests/golden"], cwd=REPO, capture_output=True, text=True)
    changed = diff.stdout.strip()
    if changed:
        print("changed goldens (explain these in the PR):\n" + changed)
    else:
        print("goldens unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
