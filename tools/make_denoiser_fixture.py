#!/usr/bin/env python3
"""Fixtures for the native denoiser tests (tests/test_denoise.cpp, tests/test_denoise_gpu.cpp).

Builds small U-Nets with fixed random weights, exports them with lumen-export-weights, and records
PyTorch fp32 outputs (python/src/lumen/infer.py, the same code path as lumen-infer) for a synthetic
frame whose size is not a multiple of the network stride. The C++ CPU reference must match these
to float precision, and the CUDA kernels must match the CPU reference within fp16 tolerance.

    python tools/make_denoiser_fixture.py          # rewrites tests/fixtures/denoiser/

Files per variant <v>: <v>.lwt and <v>_expected.bin; one shared frame.bin. .bin layout (little
endian): int32 height, int32 width, then float32 planes as listed in FRAME_FIELDS / [rgb].
Needs the denoiser package (pip install -e python/).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import torch

from lumen.export import export_model
from lumen.infer import _run_denoise
from lumen.model import UNetDenoiser

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "denoiser"
H, W = 20, 28
FRAME_FIELDS = ("beauty", "albedo", "normal", "depth")

VARIANTS = {
    # The configuration the trained models use.
    "log1p_depthnorm": {"base_width": 8, "depth": 3, "input_transform": "log1p", "depth_normalize": True,
                        "use_normal": True, "use_depth": True, "demodulate": True, "firefly_clamp": 10.0},
    # The original encodings, no depth guide, no demodulation.
    "plain_nodepth": {"base_width": 4, "depth": 3, "input_transform": "none", "depth_normalize": False,
                      "use_normal": True, "use_depth": False, "demodulate": False, "firefly_clamp": 4.0},
}


def synthetic_frame(rng: np.random.Generator) -> dict[str, np.ndarray]:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    albedo = np.stack([0.2 + 0.6 * (xx / W), 0.5 + 0.3 * np.sin(yy / 3.0), np.full_like(xx, 0.05)], -1)
    albedo[:4, :6] = 1.0  # "background" block, albedo 1 like the renderer's misses
    shading = 0.5 + 0.5 * np.cos(xx / 5.0) * np.cos(yy / 4.0)
    beauty = albedo * shading[..., None] * rng.exponential(1.0, (H, W, 3)).astype(np.float32)
    beauty[3, 5] = [40.0, 0.0, 12.0]  # a firefly above the clamp
    normal = rng.normal(0, 1, (H, W, 3)).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    depth = (1.0 + 4.0 * xx / W + yy / H).astype(np.float32)[..., None]
    depth[:4, :6] = 0.0
    return {"beauty": beauty.astype(np.float32), "albedo": albedo.astype(np.float32),
            "normal": normal, "depth": depth}


def write_bin(path: Path, arrays: list[np.ndarray]) -> None:
    with path.open("wb") as f:
        f.write(struct.pack("<ii", H, W))
        for a in arrays:
            f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = synthetic_frame(np.random.default_rng(7))
    write_bin(OUT / "frame.bin", [frame[k] for k in FRAME_FIELDS])
    tensors = {k: torch.from_numpy(v).permute(2, 0, 1).unsqueeze(0) for k, v in frame.items()}
    for name, cfg in VARIANTS.items():
        torch.manual_seed(1234)
        channels = 3 + (3 if cfg["use_normal"] else 0) + (1 if cfg["use_depth"] else 0)
        model = UNetDenoiser(channels, 3, cfg["base_width"], cfg["depth"])
        with torch.no_grad():  # non-zero biases so the bias path is exercised
            for module in model.modules():
                if isinstance(module, torch.nn.Conv2d):
                    module.bias.uniform_(-0.2, 0.2)
        model.eval()
        export_model(model, cfg, OUT / f"{name}.lwt", {"source": {"fixture": name}})
        with torch.no_grad():
            out = _run_denoise(model, tensors["beauty"], tensors["albedo"], tensors["normal"], tensors["depth"], cfg)
        rgb = out[0].permute(1, 2, 0).numpy()
        write_bin(OUT / f"{name}_expected.bin", [rgb])
        print(f"{name}: {sum(p.numel() for p in model.parameters())} parameters, output range "
              f"[{rgb.min():.4g}, {rgb.max():.4g}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
