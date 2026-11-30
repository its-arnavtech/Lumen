import numpy as np

from lumen.exr import read_exr, write_exr


def test_exr_half_roundtrip_bit_exact(tmp_path):
    rng = np.random.default_rng(4)
    image = rng.random((9, 11, 3), dtype=np.float32).astype(np.float16)
    path = tmp_path / "image.exr"
    write_exr(path, image)
    decoded = read_exr(path)
    assert decoded.dtype == np.float16
    assert decoded.shape == image.shape
    assert np.array_equal(decoded.view(np.uint16), image.view(np.uint16))


def test_exr_single_channel_roundtrip(tmp_path):
    image = (np.arange(20, dtype=np.float16).reshape(4, 5, 1) / 10).astype(np.float16)
    path = tmp_path / "depth.exr"
    write_exr(path, image)
    assert np.array_equal(read_exr(path), image)
