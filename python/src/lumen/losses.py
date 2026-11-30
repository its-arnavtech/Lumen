"""Compressed-colour L1 and optional gradient L1 losses."""

from __future__ import annotations

import torch
from torch import nn


def power_compress(x: torch.Tensor, power: float = 0.2) -> torch.Tensor:
    return torch.clamp_min(x, 0.0).pow(power)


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
