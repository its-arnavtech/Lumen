import numpy as np
import torch

from lumen.export import conv_order, export_model, read_weights
from lumen.features import LOG_OUTPUT_MAX, decode_colour, encode_colour, encode_colour_np
from lumen.infer import _run_denoise
from lumen.losses import CompressedGradientLoss, power_compress
from lumen.model import UNetDenoiser


def test_power_compress_has_finite_gradients_at_and_below_zero():
    x = torch.tensor([-1.0, -1e-6, 0.0, 1e-6, 1.0, 100.0], requires_grad=True)
    power_compress(x).sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad > 0).all()  # negative predictions are pushed up too
    assert power_compress(torch.zeros(1)).item() == 0.0


def test_loss_gradients_are_finite_for_a_fresh_network():
    torch.manual_seed(0)
    model = UNetDenoiser(7, 3, 8, 3)
    inputs = torch.rand(2, 7, 32, 32)
    target = torch.rand(2, 3, 32, 32) * 5
    loss = CompressedGradientLoss()(model(inputs), target)  # about half the outputs are negative
    loss.backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all()


def test_log1p_encoding_round_trips_and_caps_below_fp16_overflow():
    x = torch.tensor([0.0, 0.5, 10.0, 1e4])
    y = encode_colour(x, "log1p")
    assert torch.allclose(decode_colour(y, "log1p"), x, rtol=1e-5)
    assert np.allclose(encode_colour_np(x.numpy(), "log1p"), y.numpy())
    huge = decode_colour(torch.tensor([50.0]), "log1p")
    assert huge.item() < 65504 and np.isclose(huge.item(), np.expm1(LOG_OUTPUT_MAX), rtol=1e-6)
    assert torch.equal(decode_colour(x, "none"), x)


def test_export_round_trip(tmp_path):
    torch.manual_seed(3)
    model = UNetDenoiser(7, 3, 4, 3)
    cfg = {"input_transform": "log1p", "depth_normalize": True, "firefly_clamp": 64.0}
    header = export_model(model, cfg, tmp_path / "m.lwt")
    assert header["input_transform"] == "log1p" and header["depth_normalize"] is True
    assert [t["name"] for t in header["tensors"]][::2] == [f"{n}.weight" for n in conv_order(3)]
    header2, arrays = read_weights(tmp_path / "m.lwt")
    assert header2["firefly_clamp"] == 64.0
    for name, value in model.state_dict().items():
        assert np.array_equal(arrays[name], value.numpy())


def test_depth_normalisation_makes_the_output_scale_invariant():
    torch.manual_seed(5)
    model = UNetDenoiser(7, 3, 4, 3).eval()
    cfg = {"input_transform": "log1p", "depth_normalize": True}
    noisy, albedo, normal = torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16)
    depth = torch.rand(1, 1, 16, 16) * 3 + 1
    with torch.no_grad():
        a = _run_denoise(model, noisy, albedo, normal, depth, cfg)
        b = _run_denoise(model, noisy, albedo, normal, depth * 7.5, cfg)  # same scene in other units
    assert torch.allclose(a, b, atol=1e-6)


def test_lwt_file_loads_back_as_a_pytorch_model(tmp_path):
    from lumen.infer import load_model

    torch.manual_seed(9)
    model = UNetDenoiser(7, 3, 4, 3).eval()
    cfg = {"input_transform": "log1p", "depth_normalize": True, "firefly_clamp": 64.0}
    export_model(model, cfg, tmp_path / "m.lwt")
    loaded, config = load_model(tmp_path / "m.lwt", torch.device("cpu"))
    assert config["input_transform"] == "log1p" and config["firefly_clamp"] == 64.0
    x = torch.rand(1, 7, 16, 16)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
