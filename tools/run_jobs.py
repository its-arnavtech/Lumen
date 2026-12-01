#!/usr/bin/env python3
"""Strictly sequential local GPU job queue.

Jobs are executable shell scripts in jobs/pending. The runner moves each job to
running, then done or failed, captures stdout/stderr, and appends a reproducibility
row to jobs/log.csv.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

IGNORED_DIRTY_PREFIXES = ("jobs/", "outputs/", "results/", "build/", "data/memmaps/")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def dirty_paths(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return ["<not a git repository>"]
    paths: list[str] = []
    for line in proc.stdout.splitlines():
        path = line[3:] if len(line) > 3 else ""
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if not any(path.startswith(prefix) for prefix in IGNORED_DIRTY_PREFIXES):
            paths.append(path)
    return paths


def append_log(log_path: Path, row: dict[str, object]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists()
    fieldnames = [
        "job",
        "start_utc",
        "end_utc",
        "duration_seconds",
        "commit_hash",
        "exit_code",
        "stdout_log",
        "stderr_log",
    ]
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)



def job_command(path: Path) -> list[str]:
    """Interpreter for a job file: .sh via bash (Git Bash on Windows), .py via this Python,
    .bat/.cmd via cmd.exe, .ps1 via PowerShell."""
    suffix = path.suffix.lower()
    if suffix == ".py":
        return [sys.executable, str(path)]
    if suffix in (".bat", ".cmd"):
        return ["cmd", "/c", str(path)]
    if suffix == ".ps1":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(path)]
    bash = shutil.which("bash") or "/bin/bash"
    if sys.platform == "win32" and Path(bash).as_posix().lower().endswith("system32/bash.exe"):
        # System32\bash.exe is the WSL launcher; it cannot see Windows paths. Prefer Git Bash.
        for candidate in (r"C:\Program Files\Gitinash.exe", r"C:\Program Files (x86)\Gitinash.exe"):
            if Path(candidate).is_file():
                bash = candidate
                break
    return [bash, path.as_posix()]

def run_one(job_path: Path, repo_root: Path) -> dict[str, object]:
    jobs_root = repo_root / "jobs"
    running_dir = jobs_root / "running"
    done_dir = jobs_root / "done"
    failed_dir = jobs_root / "failed"
    for directory in (running_dir, done_dir, failed_dir):
        directory.mkdir(parents=True, exist_ok=True)

    running_path = running_dir / job_path.name
    shutil.move(str(job_path), running_path)
    stdout_path = running_path.with_suffix(running_path.suffix + ".stdout.log")
    stderr_path = running_path.with_suffix(running_path.suffix + ".stderr.log")
    start = utc_now()
    started = time.perf_counter()
    with (
        stdout_path.open("w", encoding="utf-8") as stdout,
        stderr_path.open("w", encoding="utf-8") as stderr,
    ):
        proc = subprocess.run(
            job_command(running_path),
            cwd=repo_root,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    end = utc_now()
    duration = time.perf_counter() - started
    success = proc.returncode == 0
    destination_dir = done_dir if success else failed_dir
    destination = destination_dir / running_path.name
    shutil.move(str(running_path), destination)
    final_stdout = destination_dir / stdout_path.name
    final_stderr = destination_dir / stderr_path.name
    shutil.move(str(stdout_path), final_stdout)
    shutil.move(str(stderr_path), final_stderr)
    row = {
        "job": job_path.name,
        "start_utc": start,
        "end_utc": end,
        "duration_seconds": f"{duration:.3f}",
        "commit_hash": git_commit(repo_root),
        "exit_code": proc.returncode,
        "stdout_log": str(final_stdout),
        "stderr_log": str(final_stderr),
    }
    append_log(jobs_root / "log.csv", row)
    return row


def run_queue(repo_root: Path, allow_dirty: bool = False) -> list[dict[str, object]]:
    repo_root = repo_root.resolve()
    dirty = dirty_paths(repo_root)
    if dirty and not allow_dirty:
        raise RuntimeError(
            "repository is dirty; commit first or pass --allow-dirty. Dirty paths: "
            + ", ".join(dirty[:10])
        )
    pending = repo_root / "jobs" / "pending"
    pending.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for job in sorted(
        path
        for path in pending.iterdir()
        if path.is_file() and not path.name.startswith(".")
    ):
        rows.append(run_one(job, repo_root))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument(
        "--watch", action="store_true", help="keep polling for new jobs"
    )
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    args = parser.parse_args(argv)

    try:
        if not args.watch:
            rows = run_queue(args.repo_root, allow_dirty=args.allow_dirty)
            print(f"completed {len(rows)} job(s)")
            return 0
        while True:
            rows = run_queue(args.repo_root, allow_dirty=args.allow_dirty)
            for row in rows:
                print(
                    f"{row['job']}: exit {row['exit_code']} ({row['duration_seconds']} s)",
                    flush=True,
                )
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("queue interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"queue failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
