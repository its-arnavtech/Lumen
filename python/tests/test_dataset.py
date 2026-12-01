import numpy as np
import torch

from lumen.convert import convert_dataset
from lumen.dataset import MemmapCropDataset
from lumen.exr import read_exr


def test_converter_roundtrip_bit_exact(tmp_path):
    out = tmp_path / "memmaps"
    convert_dataset("data/fixtures/tiny", out)
    noisy = np.load(out / "train_noisy.npy", mmap_mode="r")
    original = read_exr("data/fixtures/tiny/toy/0000/beauty_s0.exr")
    assert noisy.dtype == np.float16
    assert np.array_equal(noisy[0, 0].view(np.uint16), original.view(np.uint16))


def test_crop_dataset_shapes_and_channels(tmp_path):
    out = tmp_path / "memmaps"
    convert_dataset("data/fixtures/tiny", out)
    dataset = MemmapCropDataset(out, crop_size=32, training=False)
    sample = dataset[0]
    assert sample["input"].shape == (7, 32, 32)
    assert sample["target"].shape == (3, 32, 32)
    assert sample["albedo"].shape == (3, 32, 32)
    assert torch.isfinite(sample["input"]).all()


def test_ablation_input_channel_counts(tmp_path):
    out = tmp_path / "memmaps"
    convert_dataset("data/fixtures/tiny", out)
    colour_only = MemmapCropDataset(out, crop_size=32, use_normal=False, use_depth=False)
    colour_normal = MemmapCropDataset(out, crop_size=32, use_normal=True, use_depth=False)
    assert colour_only.input_channels == 3
    assert colour_normal.input_channels == 6
