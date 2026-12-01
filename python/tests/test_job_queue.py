import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import run_jobs  # noqa: E402


def init_repo(path: Path) -> None:
    subprocess.run(["git", "init"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    (path / "tracked.txt").write_text("clean\n")
    subprocess.run(["git", "add", "tracked.txt"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=path, check=True, capture_output=True)


def test_two_jobs_run_in_order_failure_does_not_stop_queue(tmp_path):
    init_repo(tmp_path)
    pending = tmp_path / "jobs" / "pending"
    pending.mkdir(parents=True)
    (pending / "01_fail.sh").write_text("echo first\necho problem >&2\nexit 3\n")
    (pending / "02_ok.sh").write_text("echo second > job_output.txt\n")
    rows = run_jobs.run_queue(tmp_path, allow_dirty=False)
    assert [row["exit_code"] for row in rows] == [3, 0]
    assert (tmp_path / "jobs" / "failed" / "01_fail.sh").is_file()
    assert (tmp_path / "jobs" / "done" / "02_ok.sh").is_file()
    assert (tmp_path / "job_output.txt").read_text() == "second\n"
    with (tmp_path / "jobs" / "log.csv").open() as stream:
        logged = list(csv.DictReader(stream))
    assert len(logged) == 2
    assert logged[0]["job"] == "01_fail.sh"
    assert logged[1]["job"] == "02_ok.sh"
    assert len(logged[0]["commit_hash"]) >= 7


def test_queue_refuses_dirty_tree(tmp_path):
    init_repo(tmp_path)
    (tmp_path / "uncommitted.py").write_text("x=1\n")
    try:
        run_jobs.run_queue(tmp_path, allow_dirty=False)
    except RuntimeError as exc:
        assert "repository is dirty" in str(exc)
    else:
        raise AssertionError("expected dirty-tree refusal")
