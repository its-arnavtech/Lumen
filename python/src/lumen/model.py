"""Configurable U-Net denoiser."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Up(nn.Module):
    def __init__(self, lower_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = DoubleConv(lower_channels + skip_channels, out_channels)

    def forward(self, lower: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        lower = F.interpolate(lower, scale_factor=2, mode="nearest")
        dy = skip.shape[-2] - lower.shape[-2]
        dx = skip.shape[-1] - lower.shape[-1]
        if dy or dx:
            lower = F.pad(lower, (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2))
        return self.conv(torch.cat([skip, lower], dim=1))


class UNetDenoiser(nn.Module):
    """3-4 level U-Net with configurable width.

    With the default depth of 3 and base width 32 the network is in the planned
    1-4 million parameter range. Increasing depth or width is an ablation, not a
    silent default change.
    """

    def __init__(
        self,
        input_channels: int = 7,
        output_channels: int = 3,
        base_width: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        if depth not in (3, 4):
            raise ValueError("depth must be 3 or 4")
        if base_width < 1:
            raise ValueError("base_width must be positive")
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.base_width = base_width
        self.depth = depth

        widths = [base_width * (2**level) for level in range(depth)]
        self.inc = DoubleConv(input_channels, widths[0])
        self.downs = nn.ModuleList(
            [Down(widths[level], widths[level + 1]) for level in range(depth - 1)]
        )
        self.ups = nn.ModuleList()
        for level in reversed(range(depth - 1)):
            self.ups.append(Up(widths[level + 1], widths[level], widths[level]))
        self.outc = nn.Conv2d(widths[0], output_channels, kernel_size=1)

    @property
    def stride(self) -> int:
        return 2 ** (self.depth - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.inc(x)]
        current = skips[0]
        for down in self.downs:
            current = down(current)
            skips.append(current)
        current = skips.pop()
        for up in self.ups:
            skip = skips.pop()
            current = up(current, skip)
        return self.outc(current)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
