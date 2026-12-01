"""Network input/output encoding shared by training, PyTorch inference and the native CUDA denoiser.

Two optional encodings, both recorded in the checkpoint config so a checkpoint always decodes the way
it was trained (older checkpoints without the keys use the identity encodings):

* ``input_transform: log1p`` feeds ``log(1 + c)`` of the (demodulated) colour to the network and reads
  its output in the same space, ``c = exp(y) - 1``. HDR radiance spans several orders of magnitude;
  the log keeps fireflies and dark regions in a range a small convolutional network handles well.
* ``depth_normalize: true`` divides depth by the frame's largest depth so scenes of any scale feed
  values in [0, 1]. Training crops use the max of the full frame, like inference does.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

# exp(10.5) - 1 ~ 3.6e4: above any demodulated radiance the firefly clamp lets through (10 / 1e-3 ->
# log1p ~ 9.2) and below the fp16 maximum (65504), so fp16 inference cannot overflow.
LOG_OUTPUT_MAX = 10.5


def input_transform(config: dict[str, Any] | Any) -> str:
    value = config.get("input_transform") if isinstance(config, dict) else getattr(config, "input_transform", None)
    value = (value or "none").lower()
    if value not in ("none", "log1p"):
        raise ValueError(f"unknown input_transform {value!r} (none, log1p)")
    return value


def depth_normalize(config: dict[str, Any] | Any) -> bool:
    value = config.get("depth_normalize") if isinstance(config, dict) else getattr(config, "depth_normalize", None)
    return bool(value)


def encode_colour_np(colour: np.ndarray, transform: str) -> np.ndarray:
    return np.log1p(np.maximum(colour, 0.0)) if transform == "log1p" else colour


def encode_colour(colour: torch.Tensor, transform: str) -> torch.Tensor:
    return torch.log1p(torch.clamp_min(colour, 0.0)) if transform == "log1p" else colour


def decode_colour(output: torch.Tensor, transform: str) -> torch.Tensor:
    if transform == "log1p":
        return torch.expm1(torch.clamp(output, max=LOG_OUTPUT_MAX))
    return output


def depth_scale_np(depth: np.ndarray) -> float:
    """Largest depth of a frame (background pixels are 0); 1.0 for an empty frame."""
    peak = float(np.max(depth)) if depth.size else 0.0
    return peak if peak > 0.0 else 1.0
