"""Classical denoising baselines used only as comparisons."""

from __future__ import annotations

import numpy as np


def _pad_edge(image: np.ndarray, radius: int) -> np.ndarray:
    return np.pad(image, ((radius, radius), (radius, radius), (0, 0)), mode="edge")


def _shifted(
    padded: np.ndarray, dy: int, dx: int, radius: int, height: int, width: int
) -> np.ndarray:
    return padded[
        radius + dy : radius + dy + height,
        radius + dx : radius + dx + width,
        :,
    ]


def gaussian_filter(image: np.ndarray, sigma: float = 1.0, radius: int = 2) -> np.ndarray:
    """Small separable-weight Gaussian approximation implemented with NumPy."""

    coords = np.arange(-radius, radius + 1, dtype=np.float32)
    weights2d = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2 * sigma * sigma))
    weights2d /= weights2d.sum()
    height, width, _ = image.shape
    padded = _pad_edge(image.astype(np.float32), radius)
    out = np.zeros_like(image, dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            out += weights2d[dy + radius, dx + radius] * _shifted(
                padded, dy, dx, radius, height, width
            )
    return out


def joint_bilateral_filter(
    image: np.ndarray,
    normal: np.ndarray,
    depth: np.ndarray,
    radius: int = 2,
    sigma_spatial: float = 1.5,
    sigma_colour: float = 0.25,
    sigma_normal: float = 0.35,
    sigma_depth: float = 0.25,
) -> np.ndarray:
    """Joint bilateral filter guided by colour similarity, normals, and depth."""

    src = image.astype(np.float32)
    nrm = normal.astype(np.float32)
    dep = depth.astype(np.float32)
    height, width, _ = src.shape
    padded_src = _pad_edge(src, radius)
    padded_nrm = _pad_edge(nrm, radius)
    padded_dep = _pad_edge(dep, radius)
    accum = np.zeros_like(src)
    weight_sum = np.zeros(src.shape[:2] + (1,), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted_src = _shifted(padded_src, dy, dx, radius, height, width)
            shifted_nrm = _shifted(padded_nrm, dy, dx, radius, height, width)
            shifted_dep = _shifted(padded_dep, dy, dx, radius, height, width)
            spatial = (dx * dx + dy * dy) / (2 * sigma_spatial * sigma_spatial)
            colour = np.sum((shifted_src - src) ** 2, axis=-1, keepdims=True) / (
                2 * sigma_colour * sigma_colour
            )
            normal_term = np.sum((shifted_nrm - nrm) ** 2, axis=-1, keepdims=True) / (
                2 * sigma_normal * sigma_normal
            )
            depth_term = ((shifted_dep - dep) ** 2) / (2 * sigma_depth * sigma_depth)
            weight = np.exp(-(spatial + colour + normal_term + depth_term)).astype(np.float32)
            accum += weight * shifted_src
            weight_sum += weight
    return accum / np.maximum(weight_sum, 1e-6)


def atrous_wavelet_filter(
    image: np.ndarray,
    normal: np.ndarray,
    depth: np.ndarray,
    iterations: int = 3,
) -> np.ndarray:
    """Edge-avoiding à-trous-inspired multi-scale filter.

    This is a compact implementation for harness comparisons: each iteration uses a
    progressively wider edge-aware average. It is not presented as part of the Lumen
    solution and should be replaced by Tony's reference implementation if available.
    """

    current = image.astype(np.float32)
    for level in range(iterations):
        radius = 2**level
        smoothed = joint_bilateral_filter(
            current,
            normal,
            depth,
            radius=max(1, radius),
            sigma_spatial=float(max(1, radius)),
            sigma_colour=0.3 / (level + 1),
            sigma_normal=0.4,
            sigma_depth=0.3,
        )
        current = 0.65 * smoothed + 0.35 * current
    return current


def classical_baselines(
    noisy: np.ndarray, normal: np.ndarray, depth: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        "gaussian": gaussian_filter(noisy),
        "joint_bilateral": joint_bilateral_filter(noisy, normal, depth),
        "atrous": atrous_wavelet_filter(noisy, normal, depth),
    }
