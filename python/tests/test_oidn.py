import json

from lumen.oidn import run_oidn_frame, run_oidn_split


def test_oidn_unavailable_is_explicit_comparison_row(tmp_path):
    result = run_oidn_frame(
        "data/fixtures/tiny/toy/0000",
        tmp_path / "oidn",
        executable=str(tmp_path / "missing-oidn"),
    )
    assert result["status"] == "unavailable"
    assert result["comparison_only"] is True
    assert (
        json.loads((tmp_path / "oidn" / "oidn_status.json").read_text())["status"] == "unavailable"
    )


def test_oidn_split_iterates_manifest_frames(tmp_path):
    results = run_oidn_split(
        "data/fixtures/tiny",
        "train",
        tmp_path / "oidn_split",
        executable=str(tmp_path / "missing-oidn"),
    )
    assert len(results) == 2
    assert all(result["status"] == "unavailable" for result in results)
