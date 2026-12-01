#!/usr/bin/env python3
"""Record host hardware/software details in ENVIRONMENT.md."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


def command_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT
        ).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def main() -> int:
    try:
        import torch

        torch_version = torch.__version__
        cuda = torch.version.cuda or "unavailable"
        gpu = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "unavailable"
        )
    except Exception as exc:
        torch_version = f"unavailable: {exc}"
        cuda = "unavailable"
        gpu = "unavailable"
    nvidia = command_output(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    )
    cmake = command_output(["cmake", "--version"]).splitlines()[0]
    cxx = command_output(["c++", "--version"]).splitlines()[0]
    text = f"""# Environment

Recorded automatically by `python tools/record_environment.py`. Re-run on the measurement host before logging benchmark results.

| Item | Value |
| --- | --- |
| GPU | {gpu} |
| GPU driver / nvidia-smi | {nvidia} |
| CUDA toolkit reported by PyTorch | {cuda} |
| C++ compiler | {cxx} |
| CMake | {cmake} |
| Python | {sys.version.split()[0]} |
| PyTorch | {torch_version} |
| CPU/platform | {platform.platform()} |
| Processor | {platform.processor() or platform.machine()} |
| Image I/O | internal uncompressed scanline EXR fallback; optional OpenEXR backend |

Every result in `results/` must include the commit hash.
"""
    Path("ENVIRONMENT.md").write_text(text, encoding="utf-8")
    print("wrote ENVIRONMENT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
