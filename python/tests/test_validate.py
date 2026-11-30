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
