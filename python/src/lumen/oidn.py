"""Intel Open Image Denoise comparison adapter.

OIDN is an off-the-shelf baseline only. It is not part of the Lumen solution.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .train import git_commit


def find_oidn() -> str | None:
    return shutil.which("oidnDenoise") or shutil.which("oidnDenoise.exe")


def run_oidn_frame(
    frame_dir: str | Path,
    output_dir: str | Path,
    seed: int = 0,
    executable: str | None = None,
    timeout: float = 120.0,
) -> dict[str, object]:
    frame_dir = Path(frame_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    exe = executable or find_oidn()
    output = output_dir / f"denoised_s{seed}.exr"
    if not exe or (Path(exe).is_absolute() and not Path(exe).is_file()):
        result = {
            "status": "unavailable",
            "reason": "oidnDenoise executable not found on PATH",
            "comparison_only": True,
            "commit_hash": git_commit(),
        }
        (output_dir / "oidn_status.json").write_text(json.dumps(result, indent=2) + "\n")
        return result

    noisy = frame_dir / f"beauty_s{seed}.exr"
    command = [
        exe,
        "-hdr",
        str(noisy),
        "-alb",
        str(frame_dir / "albedo.exr"),
        "-nrm",
        str(frame_dir / "normal.exr"),
        "-o",
        str(output),
    ]
    started = time.perf_counter()
    proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    result = {
        "status": "ok" if proc.returncode == 0 and output.is_file() else "failed",
        "command": command,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "wall_time_ms_including_io": elapsed_ms,
        "output": str(output),
        "comparison_only": True,
        "commit_hash": git_commit(),
    }
    (output_dir / "oidn_status.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_oidn_split(
    dataset_root: str | Path,
    split: str,
    output_root: str | Path,
    seed: int = 0,
    executable: str | None = None,
) -> list[dict[str, object]]:
    dataset_root = Path(dataset_root)
    manifest = json.loads((dataset_root / "manifest.json").read_text(encoding="utf-8"))
    results = []
    for scene in manifest["scenes"].get(split, []):
        for frame in manifest["frames"][scene]:
            results.append(
                run_oidn_frame(
                    dataset_root / scene / frame,
                    Path(output_root) / scene / frame,
                    seed=seed,
                    executable=executable,
                )
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="frame directory, or dataset root with --split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--executable")
    parser.add_argument("--split", help="run every frame in this dataset split")
    args = parser.parse_args(argv)
    if args.split:
        results = run_oidn_split(
            args.input, args.split, args.output, seed=args.seed, executable=args.executable
        )
        print(json.dumps({"frames": len(results), "results": results}, indent=2))
        return 0 if all(r["status"] in {"ok", "unavailable"} for r in results) else 1
    result = run_oidn_frame(args.input, args.output, seed=args.seed, executable=args.executable)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] in {"ok", "unavailable"} else 1


if __name__ == "__main__":
    sys.exit(main())
