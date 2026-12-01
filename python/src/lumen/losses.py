"""Compressed-colour L1 and optional gradient L1 losses."""

from __future__ import annotations

import torch
from torch import nn

POWER_EPS = 1e-2


def power_compress(x: torch.Tensor, power: float = 0.2) -> torch.Tensor:
    """Odd, monotonic power curve: sign(x) * ((|x| + eps)^p - eps^p).

    The plain ``clamp_min(x, 0) ** p`` has an infinite derivative at 0, so any non-positive prediction
    produced ``inf * 0 = NaN`` gradients (AMP then skipped every optimizer step), and negative
    predictions got no gradient back towards the target. This curve is 0 at 0, has a finite slope
    there (p * eps^(p-1), about 8), and equals the old curve up to the eps shift for positive values.
    """
    # Two clamped branches rather than sign(x) * f(|x|): sign() and abs() have zero derivative at
    # exactly 0, which an fp16 output can hit; the clamps pass the gradient at the boundary.
    offset = POWER_EPS**power
    positive = (torch.clamp_min(x, 0.0) + POWER_EPS).pow(power) - offset
    negative = (torch.clamp_min(-x, 0.0) + POWER_EPS).pow(power) - offset
    return positive - negative


def spatial_gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    return dx, dy


class CompressedGradientLoss(nn.Module):
    def __init__(
        self,
        colour_weight: float = 0.9,
        gradient_weight: float = 0.1,
        power: float = 0.2,
    ) -> None:
        super().__init__()
        self.colour_weight = float(colour_weight)
        self.gradient_weight = float(gradient_weight)
        self.power = float(power)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_c = power_compress(prediction, self.power)
        target_c = power_compress(target, self.power)
        colour = torch.mean(torch.abs(pred_c - target_c))
        if self.gradient_weight == 0.0:
            return self.colour_weight * colour
        pred_dx, pred_dy = spatial_gradients(pred_c)
        target_dx, target_dy = spatial_gradients(target_c)
        gradient = torch.mean(torch.abs(pred_dx - target_dx)) + torch.mean(
            torch.abs(pred_dy - target_dy)
        )
        return self.colour_weight * colour + self.gradient_weight * gradient
