import csv
import math

import torch

from lumen.convert import convert_dataset
from lumen.losses import CompressedGradientLoss
from lumen.metrics import psnr, rmse, ssim
from lumen.model import UNetDenoiser, parameter_count
from lumen.train import TrainConfig, train


def test_unet_forward_and_parameter_budget():
    model = UNetDenoiser(base_width=32, depth=4)
    x = torch.randn(2, 7, 32, 32)
    y = model(x)
    assert y.shape == (2, 3, 32, 32)
    assert 1_000_000 <= parameter_count(model) <= 4_000_000


def test_metrics_known_cases():
    x = torch.linspace(0, 1, 32).reshape(1, 1, 4, 8)
    assert math.isinf(float(psnr(x, x)))
    assert float(rmse(x, x)) == 0.0
    assert abs(float(ssim(x, x)) - 1.0) < 1e-5
    noisy = x + 0.1
    assert float(psnr(noisy, x, data_range=1.0)) < 20.1


def test_loss_decreases_on_trivial_batch():
    torch.manual_seed(0)
    model = UNetDenoiser(base_width=4, depth=3)
    criterion = CompressedGradientLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.rand(2, 7, 16, 16)
    target = torch.rand(2, 3, 16, 16)
    initial = float(criterion(model(x), target).detach())
    for _ in range(20):
        opt.zero_grad()
        loss = criterion(model(x), target)
        loss.backward()
        opt.step()
    final = float(criterion(model(x), target).detach())
    assert final < initial


def test_training_smoke_checkpoint_and_csv(tmp_path):
    memmaps = tmp_path / "memmaps"
    convert_dataset("data/fixtures/tiny", memmaps)
    output = tmp_path / "train"
    config = TrainConfig(
        data_root=str(memmaps),
        output_dir=str(output),
        crop_size=32,
        batch_size=2,
        epochs=1,
        base_width=4,
        device="cpu",
        amp=False,
        channels_last=False,
        max_train_batches=1,
        validation_batches=1,
    )
    summary = train(config)
    assert summary["epochs_completed"] == 1
    assert (output / "checkpoints" / "last.pt").is_file()
    assert (output / "checkpoints" / "best.pt").is_file()
    with (output / "validation_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert "val_psnr" in rows[0]


def test_overfit_one_batch_cli_mode(tmp_path):
    memmaps = tmp_path / "memmaps"
    convert_dataset("data/fixtures/tiny", memmaps)
    output = tmp_path / "overfit"
    config = TrainConfig(
        data_root=str(memmaps),
        output_dir=str(output),
        crop_size=32,
        batch_size=2,
        epochs=1,
        base_width=4,
        device="cpu",
        amp=False,
        channels_last=False,
        max_train_batches=1,
        validation_batches=1,
        overfit_iterations=5,
        learning_rate=0.01,
    )
    result = train(config, overfit=True)
    assert result["final_loss"] < result["initial_loss"]


def test_training_resume_completes_remaining_epoch(tmp_path):
    memmaps = tmp_path / "memmaps"
    convert_dataset("data/fixtures/tiny", memmaps)
    output = tmp_path / "train_resume"
    base = dict(
        data_root=str(memmaps),
        output_dir=str(output),
        crop_size=32,
        batch_size=2,
        base_width=4,
        device="cpu",
        amp=False,
        channels_last=False,
        max_train_batches=1,
        validation_batches=1,
    )
    train(TrainConfig(epochs=1, **base))
    summary = train(TrainConfig(epochs=2, **base), resume=output / "checkpoints" / "last.pt")
    assert summary["epochs_completed"] == 1
    with (output / "validation_log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert rows[-1]["epoch"] == "1"
