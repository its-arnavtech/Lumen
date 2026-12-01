import json

from lumen.convert import convert_dataset
from lumen.e2e import run_e2e
from lumen.train import TrainConfig, train


def test_e2e_synthetic_smoke_pipeline(tmp_path):
    memmaps = tmp_path / "memmaps"
    convert_dataset("data/fixtures/tiny", memmaps)
    train_output = tmp_path / "train"
    config = TrainConfig(
        data_root=str(memmaps),
        output_dir=str(train_output),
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
    train(config)
    result = run_e2e(
        tmp_path / "synthetic",
        train_output / "checkpoints" / "best.pt",
        tmp_path / "g2",
        allow_synthetic_smoke=True,
        device="cpu",
    )
    assert result["pipeline_complete"]
    assert result["synthetic_smoke"]
    assert result["status"] == "not_passed"
    assert (tmp_path / "g2" / "evaluation.csv").is_file()
    saved = json.loads((tmp_path / "g2" / "g2_result.json").read_text())
    assert saved["frames_denoised"] == 4
