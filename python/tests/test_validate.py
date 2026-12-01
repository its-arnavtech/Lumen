import shutil

import numpy as np

from lumen.exr import read_exr, write_exr
from lumen.validate import validate_dataset

FIXTURE = "data/fixtures/tiny"


def copy_fixture(tmp_path):
    target = tmp_path / "tiny"
    shutil.copytree(FIXTURE, target)
    return target


def test_fixture_passes_validator():
    result = validate_dataset(FIXTURE)
    assert result.ok, result.errors
    assert result.checked_files == 24


def test_validator_catches_injected_nan(tmp_path):
    root = copy_fixture(tmp_path)
    path = root / "toy" / "0000" / "ref.exr"
    image = read_exr(path).copy()
    image[0, 0, 0] = np.nan
    write_exr(path, image)
    result = validate_dataset(root)
    assert not result.ok
    assert any("NaN or Inf" in error for error in result.errors)


def test_validator_catches_wrong_shape(tmp_path):
    root = copy_fixture(tmp_path)
    path = root / "toy" / "0000" / "albedo.exr"
    write_exr(path, np.zeros((16, 16, 3), dtype=np.float16))
    result = validate_dataset(root)
    assert not result.ok
    assert any("shape" in error for error in result.errors)


def test_validator_catches_missing_file(tmp_path):
    root = copy_fixture(tmp_path)
    (root / "toy" / "0001" / "beauty_s3.exr").unlink()
    result = validate_dataset(root)
    assert not result.ok
    assert any("missing file" in error for error in result.errors)


def test_renderer_manifest_with_empty_splits_and_bad_ranges(tmp_path):
    import json
    import shutil
    from pathlib import Path

    from lumen.validate import validate_dataset

    src = Path("data/fixtures/tiny")
    shutil.copytree(src, tmp_path / "d")
    manifest = json.loads((src / "manifest.json").read_text())
    scene = next(iter(manifest["frames"]))
    count = len(manifest["frames"][scene])
    renderer_form = {
        **{k: v for k, v in manifest.items() if k not in ("frames", "scenes", "commit_hash")},
        "commit": "0123456789",
        "frames": {scene: count},
        "scenes": {"train": [], "val": [], "test": [scene]},
        "splits": {"train": [], "val": [], "test": [{"scene": scene, "frames": [0, count]}]},
    }
    (tmp_path / "d" / "manifest.json").write_text(json.dumps(renderer_form))
    assert validate_dataset(tmp_path / "d").ok  # held-out-only: empty train/val are fine

    renderer_form["splits"]["val"] = [{"scene": scene, "frames": [50, 60]}]
    (tmp_path / "d" / "manifest.json").write_text(json.dumps(renderer_form))
    result = validate_dataset(tmp_path / "d")
    assert any("select no frames" in e for e in result.errors)
