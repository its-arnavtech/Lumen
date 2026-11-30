from lumen.contact_sheet import make_contact_sheet
from lumen.plot_training import plot_training


def test_contact_sheet_and_training_plot(tmp_path):
    image = "data/fixtures/tiny/toy/0000/ref.exr"
    out = tmp_path / "sheet.png"
    make_contact_sheet(
        [("reference", image), ("noisy", "data/fixtures/tiny/toy/0000/beauty_s0.exr")], out
    )
    assert out.is_file()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    log = tmp_path / "validation_log.csv"
    log.write_text(
        "epoch,train_loss,val_psnr,val_ssim,learning_rate,epoch_seconds,peak_vram_gb\n0,1,10,0.5,0.001,1,0\n1,0.5,12,0.6,0.0005,1,0\n"
    )
    svg = tmp_path / "curve.svg"
    plot_training(log, svg)
    assert "<svg" in svg.read_text()
