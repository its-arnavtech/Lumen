"""PSNR, SSIM, and RMSE utilities with deterministic reference behaviour."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _as_float_tensor(x: torch.Tensor) -> torch.Tensor:
    return x.detach().float()


def rmse(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = _as_float_tensor(prediction)
    target = _as_float_tensor(target)
    return torch.sqrt(torch.mean((prediction - target) ** 2))


def psnr(prediction: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    prediction = _as_float_tensor(prediction)
    target = _as_float_tensor(target)
    mse = torch.mean((prediction - target) ** 2)
    if float(mse) == 0.0:
        return torch.tensor(float("inf"), device=prediction.device)
    return 10.0 * torch.log10(torch.tensor(data_range * data_range, device=prediction.device) / mse)


def _uniform_filter(x: torch.Tensor, window: int) -> torch.Tensor:
    channels = x.shape[1]
    kernel = torch.ones(channels, 1, window, window, device=x.device, dtype=x.dtype) / float(
        window * window
    )
    return F.conv2d(x, kernel, groups=channels)


def ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window: int = 7,
) -> torch.Tensor:
    """Mean structural similarity for image batches.

    Uses the standard Gaussian-free uniform-window formulation. For images smaller
    than the window it reduces to global statistics, which keeps tests and tiny
    fixtures deterministic.
    """

    x = _as_float_tensor(prediction)
    y = _as_float_tensor(target)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    if x.shape[-2] >= window and x.shape[-1] >= window:
        ux = _uniform_filter(x, window)
        uy = _uniform_filter(y, window)
        uxx = _uniform_filter(x * x, window)
        uyy = _uniform_filter(y * y, window)
        uxy = _uniform_filter(x * y, window)
    else:
        ux = x.mean(dim=(-2, -1), keepdim=True)
        uy = y.mean(dim=(-2, -1), keepdim=True)
        uxx = (x * x).mean(dim=(-2, -1), keepdim=True)
        uyy = (y * y).mean(dim=(-2, -1), keepdim=True)
        uxy = (x * y).mean(dim=(-2, -1), keepdim=True)
    vx = uxx - ux * ux
    vy = uyy - uy * uy
    vxy = uxy - ux * uy
    value = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return value.mean()


def gamma_encode(x: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
    return torch.clamp_min(x, 0.0).pow(1.0 / gamma)


def finite_or_zero(value: float) -> float:
    return value if math.isfinite(value) else 999.0
