from lumen.ablations import VARIANTS, write_queue_scripts
from lumen.train import load_config


def test_ablation_configs_cover_required_axes():
    configs = {name: load_config(f"configs/ablations/{name}.yaml") for name in VARIANTS}
    assert not configs["a1_colour_only"].use_normal
    assert not configs["a1_colour_only"].use_depth
    assert configs["a1_colour_normal"].use_normal
    assert not configs["a1_colour_normal"].use_depth
    assert configs["a1_colour_normal_depth"].use_depth
    assert configs["a2_demod_on"].demodulate
    assert not configs["a2_demod_off"].demodulate
    assert configs["a3_gradient_on"].gradient_weight > 0
    assert configs["a3_gradient_off"].gradient_weight == 0
    assert [configs[f"a4_width{width}"].base_width for width in (16, 32, 48)] == [16, 32, 48]


def test_write_ablation_queue_scripts(tmp_path):
    written = write_queue_scripts(tmp_path)
    assert len(written) == len(VARIANTS)
    assert all(path.is_file() for path in written)
    assert "lumen-train configs/ablations/a1_colour_only.yaml" in written[0].read_text()
