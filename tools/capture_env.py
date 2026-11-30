#!/usr/bin/env python3
"""Capture the hardware and software environment for a Lumen result.

Every benchmark number must be logged with hardware, driver and commit hash
(PDD NFR-6). Experiment drivers import `capture()` and embed the result in
their CSV/JSON output; run this file directly to print the block for
ENVIRONMENT.md.

    python tools/capture_env.py            # markdown table
    python tools/capture_env.py --json     # JSON object

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return (out.stdout or out.stderr).strip()


def git_info() -> dict:
    commit = _run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT)
    branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT)
    return {
        "commit": commit or "unknown",
        "dirty": bool(status) if status is not None else None,
        "branch": branch or "unknown",
    }


def gpu_info() -> dict:
    out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits"])
    if not out:
        return {"gpu": "none detected", "driver": None, "vram_mib": None}
    first = out.splitlines()[0]
    name, driver, mem = [p.strip() for p in first.split(",")]
    return {"gpu": name, "driver": driver, "vram_mib": int(float(mem))}


def _find_nvcc() -> str | None:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cand = Path(cuda_path) / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")
        if cand.exists():
            return str(cand)
    return None


def cuda_info() -> dict:
    nvcc = _find_nvcc()
    if not nvcc:
        # Fall back to the runtime version the built renderer reports.
        for exe in (REPO_ROOT / "build" / "apps" / "lumen_render.exe", REPO_ROOT / "build" / "apps" / "lumen_render"):
            if exe.exists():
                m = re.search(r"runtime (\d+)", _run([str(exe), "--version"]) or "")
                if m:
                    v = int(m.group(1))
                    return {"cuda_toolkit": f"runtime {v // 1000}.{(v % 1000) // 10}"}
        return {"cuda_toolkit": None}
    out = _run([nvcc, "--version"]) or ""
    m = re.search(r"release ([\d.]+), V([\d.]+)", out)
    return {"cuda_toolkit": m.group(2) if m else out.splitlines()[-1] if out else None}


def compiler_info() -> dict:
    info = {}
    if os.name == "nt" and shutil.which("cl"):
        # cl prints its version banner on stderr.
        try:
            p = subprocess.run(["cl"], capture_output=True, text=True, timeout=20)
            m = re.search(r"Version ([\d.]+)", p.stderr or "")
            if m:
                info["cxx"] = f"MSVC {m.group(1)}"
        except (OSError, subprocess.SubprocessError):
            pass
    if "cxx" not in info:
        for cc in ("c++", "g++", "clang++"):
            exe = shutil.which(cc)
            if exe:
                out = _run([exe, "--version"])
                if out:
                    info["cxx"] = out.splitlines()[0]
                    break
    cmake = _run(["cmake", "--version"])
    info["cmake"] = cmake.splitlines()[0].replace("cmake version ", "") if cmake else None
    return info


def cpu_info() -> dict:
    name = platform.processor() or "unknown"
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    elif sys.platform == "darwin":
        name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or name
    return {"cpu": name, "logical_cores": os.cpu_count(), "ram_gib": _ram_gib()}


def _ram_gib() -> float | None:
    try:
        if os.name == "nt":
            import ctypes

            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = MemStatus()
            st.dwLength = ctypes.sizeof(MemStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 2**30, 1)
        if Path("/proc/meminfo").exists():
            kb = int(Path("/proc/meminfo").read_text().split()[1])
            return round(kb / 2**20, 1)
        if sys.platform == "darwin":
            return round(int(_run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30, 1)
    except (OSError, ValueError, AttributeError):
        return None
    return None


def python_info() -> dict:
    info = {"python": platform.python_version()}
    try:
        import numpy

        info["numpy"] = numpy.__version__
    except ImportError:
        info["numpy"] = None
    try:
        import torch  # noqa: F401  (optional: pinned by the denoiser package)

        info["torch"] = f"{torch.__version__} (cuda {torch.version.cuda})"
    except ImportError:
        info["torch"] = None
    return info


def os_name() -> str:
    if os.name == "nt":
        build = int(platform.version().split(".")[-1]) if platform.version() else 0
        release = "11" if build >= 22000 else platform.release()  # Windows 11 still reports "10"
        return f"Windows {release} ({platform.version()})"
    return f"{platform.system()} {platform.release()}"


def capture() -> dict:
    env = {}
    env.update(git_info())
    env.update(gpu_info())
    env.update(cuda_info())
    env.update(compiler_info())
    env.update(cpu_info())
    env.update(python_info())
    env["os"] = os_name()
    return env


def as_markdown(env: dict) -> str:
    rows = [
        ("GPU", f"{env['gpu']}" + (f", {env['vram_mib']} MiB" if env.get("vram_mib") else "")),
        ("GPU driver", env.get("driver")),
        ("CUDA toolkit", env.get("cuda_toolkit")),
        ("C++ compiler", env.get("cxx")),
        ("CMake", env.get("cmake")),
        ("Python", env.get("python")),
        ("NumPy", env.get("numpy")),
        ("PyTorch", env.get("torch")),
        ("CPU", f"{env['cpu']} ({env['logical_cores']} logical cores)"),
        ("RAM", f"{env['ram_gib']} GiB" if env.get("ram_gib") else None),
        ("Operating system", env.get("os")),
        ("Commit", f"{env['commit']}" + (" (dirty)" if env.get("dirty") else "")),
    ]
    lines = ["| Item | Value |", "| --- | --- |"]
    lines += [f"| {k} | {v if v is not None else 'not found'} |" for k, v in rows]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="print JSON instead of a markdown table")
    args = ap.parse_args()
    env = capture()
    print(json.dumps(env, indent=2) if args.json else as_markdown(env))
    return 0


if __name__ == "__main__":
    sys.exit(main())
