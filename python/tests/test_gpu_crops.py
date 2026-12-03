"""GpuCropLoader builds the same training samples as MemmapCropDataset (runs on the CPU device in CI)."""

import csv

import pytest
import torch
from torch.utils.data import default_collate

from lumen.convert import convert_dataset
from lumen.dataset import MemmapCropDataset
from lumen.gpu_crops import GpuCropLoader
from lumen.train import TrainConfig, train

SETTINGS = [
    dict(use_normal=True, use_depth=True, demodulate=True, colour_scaling=True, input_transform="log1p",
         depth_normalize=True, firefly_clamp=64.0),
    dict(use_normal=False, use_depth=False, demodulate=False, colour_scaling=False, input_transform="none",
         depth_normalize=False, firefly_clamp=10.0),
    dict(use_normal=True, use_depth=False, demodulate=True, colour_scaling=True, input_transform="none",
         depth_normalize=False, firefly_clamp=0.5),
]


@pytest.fixture(scope="module")
def memmaps(tmp_path_factory):
    root = tmp_path_factory.mktemp("gpu_crops") / "memmaps"
    convert_dataset("data/fixtures/tiny", root)
    return root


@pytest.mark.parametrize("noisy_on_device", [True, False])
@pytest.mark.parametrize("settings", SETTINGS)
def test_samples_match_the_cpu_dataset(memmaps, settings, noisy_on_device):
    cpu = MemmapCropDataset(memmaps, split="train", crop_size=16, training=True, seed=3, **settings)
    gpu = GpuCropLoader(memmaps, "train", torch.device("cpu"), crop_size=16, batch_size=4, seed=3,
                        noisy_on_device=noisy_on_device, **settings)
    assert len(gpu.draws) == len(cpu)
    indices = list(range(min(len(cpu), 12)))
    batch = gpu.assemble(default_collate([gpu.draws[i] for i in indices]))
    for row, index in enumerate(indices):
        expected = cpu[index]
        for name in ("input", "target", "albedo"):
            assert batch[name][row].shape == expected[name].shape, name
            torch.testing.assert_close(batch[name][row], expected[name], rtol=1e-5, atol=1e-6, msg=name)


def test_one_pass_yields_every_sample(memmaps):
    loader = GpuCropLoader(memmaps, "train", torch.device("cpu"), crop_size=16, batch_size=3, seed=0,
                           noisy_on_device=False)
    batches = list(loader)
    assert len(batches) == len(loader)
    assert sum(b["input"].shape[0] for b in batches) == len(loader.draws)
    first = batches[0]
    assert first["input"].shape[1:] == (7, 16, 16)
    assert first["target"].shape[1:] == (3, 16, 16)
    assert first["input"].dtype == torch.float32


def test_training_with_the_gpu_loader(tmp_path, memmaps):
    config = TrainConfig(data_root=str(memmaps), output_dir=str(tmp_path / "run"), crop_size=16, batch_size=2,
                         epochs=1, base_width=4, device="cpu", amp=False, channels_last=False,
                         max_train_batches=2, validation_batches=1, loader="gpu")
    summary = train(config)
    assert summary["epochs_completed"] == 1
    with (tmp_path / "run" / "validation_log.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 1


def test_unknown_loader_is_rejected(tmp_path, memmaps):
    config = TrainConfig(data_root=str(memmaps), output_dir=str(tmp_path / "bad"), device="cpu", loader="tpu")
    with pytest.raises(ValueError, match="loader"):
        train(config)
