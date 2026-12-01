"""Export a trained checkpoint to the Lumen weight file (.lwt) read by the native C++/CUDA denoiser.

Layout (little endian)::

    8 bytes   magic  b"LUMENWT1"
    uint32    header length H
    H bytes   UTF-8 JSON header: network shape, encodings, tensor list, provenance
    pad       zero bytes up to a multiple of 16 from the start of the file
    float32   every tensor of the header's "tensors" list, in order, each contiguous (PyTorch layout)

Conv weights keep the PyTorch shape ``[out, in, kh, kw]``; the native loader re-packs them for the
GPU kernels. The header records everything inference needs (demodulation, firefly clamp, input
transform, depth normalisation), so the .lwt file is self-contained.

    lumen-export-weights outputs/full_v1/checkpoints/best.pt models/lumen_unet.lwt
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .features import depth_normalize, input_transform
from .model import UNetDenoiser

MAGIC = b"LUMENWT1"
FORMAT_VERSION = 1


def conv_order(depth: int) -> list[str]:
    """State-dict prefixes of the network's convolutions in execution order."""
    names = ["inc.block.0", "inc.block.2"]
    for level in range(depth - 1):
        names += [f"downs.{level}.block.1.block.0", f"downs.{level}.block.1.block.2"]
    for index in range(depth - 1):
        names += [f"ups.{index}.conv.block.0", f"ups.{index}.conv.block.2"]
    names.append("outc")
    return names


def export_model(model: UNetDenoiser, config: dict[str, Any], path: str | Path, extra: dict[str, Any] | None = None) -> dict:
    state = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
    tensors: list[tuple[str, torch.Tensor]] = []
    for prefix in conv_order(model.depth):
        tensors.append((f"{prefix}.weight", state[f"{prefix}.weight"]))
        tensors.append((f"{prefix}.bias", state[f"{prefix}.bias"]))
    if len(tensors) != len(state):
        missing = sorted(set(state) - {name for name, _ in tensors})
        raise ValueError(f"unexpected parameters not exported: {missing}")
    header = {
        "format": FORMAT_VERSION,
        "arch": "unet",
        "input_channels": model.input_channels,
        "output_channels": model.output_channels,
        "base_width": model.base_width,
        "depth": model.depth,
        "leaky_slope": 0.1,
        "use_normal": bool(config.get("use_normal", True)),
        "use_depth": bool(config.get("use_depth", True)),
        "demodulate": bool(config.get("demodulate", True)),
        "albedo_eps": 1e-3,
        "firefly_clamp": float(config.get("firefly_clamp", 10.0)),
        "input_transform": input_transform(config),
        "depth_normalize": depth_normalize(config),
        "tensors": [{"name": name, "shape": list(t.shape)} for name, t in tensors],
        **(extra or {}),
    }
    blob = json.dumps(header, indent=1).encode("utf-8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(blob)))
        f.write(blob)
        f.write(b"\0" * ((-f.tell()) % 16))
        for _, t in tensors:
            f.write(t.numpy().astype("<f4", copy=False).tobytes())
    return header


def read_weights(path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    """Reads a .lwt file back (tests and tooling)."""
    data = Path(path).read_bytes()
    if data[:8] != MAGIC:
        raise ValueError(f"{path}: not a Lumen weight file")
    (length,) = struct.unpack_from("<I", data, 8)
    header = json.loads(data[12 : 12 + length].decode("utf-8"))
    offset = 12 + length
    offset += (-offset) % 16
    arrays = {}
    for entry in header["tensors"]:
        count = int(np.prod(entry["shape"]))
        arrays[entry["name"]] = np.frombuffer(data, "<f4", count, offset).reshape(entry["shape"])
        offset += 4 * count
    if offset != len(data):
        raise ValueError(f"{path}: {len(data) - offset} trailing bytes")
    return header, arrays


def load_lwt_model(path: str | Path) -> tuple[UNetDenoiser, dict[str, Any]]:
    """Rebuilds the PyTorch model and its inference config from a .lwt file."""
    header, arrays = read_weights(path)
    model = UNetDenoiser(header["input_channels"], header["output_channels"], header["base_width"], header["depth"])
    model.load_state_dict({name: torch.from_numpy(np.array(value)) for name, value in arrays.items()})
    keys = ("use_normal", "use_depth", "demodulate", "firefly_clamp", "input_transform", "depth_normalize",
            "base_width", "depth")
    return model.eval(), {k: header[k] for k in keys}


def export_checkpoint(checkpoint: str | Path, output: str | Path) -> dict:
    from .infer import load_model

    model, config = load_model(checkpoint, torch.device("cpu"))
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    extra = {
        "source": {
            "checkpoint": Path(checkpoint).name,
            "epoch": raw.get("epoch"),
            "best_val_psnr": raw.get("best_val_psnr"),
            "commit_hash": raw.get("commit_hash"),
            "parameter_count": raw.get("parameter_count"),
        }
    }
    return export_model(model, config, output, extra)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    header = export_checkpoint(args.checkpoint, args.output)
    size = args.output.stat().st_size
    print(f"wrote {args.output} ({size / 1e6:.2f} MB, {len(header['tensors'])} tensors, "
          f"base_width {header['base_width']}, depth {header['depth']}, transform {header['input_transform']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
