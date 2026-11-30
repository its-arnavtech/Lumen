import json

from lumen.convert import convert_dataset
from lumen.evaluate import evaluate_dataset, summarize
from lumen.infer import denoise_frame
from lumen.train import TrainConfig, train


def trained_checkpoint(tmp_path):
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
        depth=4,
        device="cpu",
        amp=False,
        channels_last=False,
        max_train_batches=1,
        validation_batches=1,
    )
    train(config)
    return output / "checkpoints" / "best.pt"


def test_inference_writes_exr_and_timing(tmp_path):
    checkpoint = trained_checkpoint(tmp_path)
    result = denoise_frame(
        checkpoint,
        "data/fixtures/tiny/toy/0000",
        tmp_path / "denoised" / "toy" / "0000",
        device_name="cpu",
        warmup=0,
        repeats=1,
    )
    assert (tmp_path / "denoised" / "toy" / "0000" / "denoised_s0.exr").is_file()
    assert result["median_ms"] >= 0
    assert result["precision"] == "fp32"
    timing = json.loads((tmp_path / "denoised" / "toy" / "0000" / "timing.json").read_text())
    assert timing["commit_hash"]


def test_evaluate_harness_outputs_rows_and_summary(tmp_path):
    checkpoint = trained_checkpoint(tmp_path)
    denoise_frame(
        checkpoint,
        "data/fixtures/tiny/toy/0000",
        tmp_path / "methods" / "ours" / "toy" / "0000",
        device_name="cpu",
        warmup=0,
        repeats=1,
    )
    rows = evaluate_dataset(
        "data/fixtures/tiny",
        {"ours": tmp_path / "methods" / "ours"},
        split="train",
        include_noisy=True,
    )
    methods = {row["method"] for row in rows}
    assert methods == {"noisy", "ours"}
    summary = summarize(rows)
    assert len(summary) == 2
    assert {row["method"]: row["frames"] for row in summary} == {"noisy": 2, "ours": 1}
