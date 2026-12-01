"""Image metrics for the evaluation harness (FR-11): RMSE, PSNR and SSIM, on linear and on gamma images.

Linear metrics use the linear radiance as stored (unclamped, so fireflies count), with PSNR/SSIM peak 1.0.
Gamma metrics first clamp to [0, 1] and encode with gamma 2.2 (the display the PDD means by "tonemapped").
PSNR is capped at 100 dB for identical images so CSV means stay finite. SSIM is Wang et al. 2004: 11x11 Gaussian
window, sigma 1.5, K1 = 0.01, K2 = 0.03, valid region only, per channel, averaged. Output names match
`psnr_linear`, `ssim_linear`, `rmse_linear`, `psnr_gamma`, `ssim_gamma`, `rmse_gamma`. NumPy only.
"""

from __future__ import annotations

import numpy as np

GAMMA = 2.2
PSNR_CAP = 100.0
SSIM_WINDOW, SSIM_SIGMA, K1, K2 = 11, 1.5, 0.01, 0.03


def gamma_encode(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), 1.0 / GAMMA)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    e = rmse(a, b)
    return PSNR_CAP if e == 0.0 else float(min(PSNR_CAP, 20.0 * np.log10(peak / e)))


def _gauss_window() -> np.ndarray:
    r = np.arange(SSIM_WINDOW) - (SSIM_WINDOW - 1) / 2.0
    w = np.exp(-(r * r) / (2 * SSIM_SIGMA ** 2))
    return w / w.sum()


def _filter_valid(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Separable valid-mode correlation of an (H, W) array with the 1-D window w."""
    n = len(w)
    h, wd = x.shape
    t = sum(w[i] * x[i:h - n + 1 + i, :] for i in range(n))
    return sum(w[j] * t[:, j:wd - n + 1 + j] for j in range(n))


def ssim(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    """Mean SSIM over channels and valid positions; images are (H, W) or (H, W, C), at least 11x11."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.ndim == 2:
        a, b = a[..., None], b[..., None]
    if a.shape[0] < SSIM_WINDOW or a.shape[1] < SSIM_WINDOW:
        raise ValueError(f"SSIM needs at least {SSIM_WINDOW}x{SSIM_WINDOW} pixels, got {a.shape[:2]}")
    w = _gauss_window()
    c1, c2 = (K1 * peak) ** 2, (K2 * peak) ** 2
    vals = []
    for c in range(a.shape[2]):
        x, y = a[..., c], b[..., c]
        mx, my = _filter_valid(x, w), _filter_valid(y, w)
        sxx = _filter_valid(x * x, w) - mx * mx
        syy = _filter_valid(y * y, w) - my * my
        sxy = _filter_valid(x * y, w) - mx * my
        s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
        vals.append(s.mean())
    return float(np.mean(vals))


def image_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {ref.shape}")
    gp, gr = gamma_encode(pred), gamma_encode(ref)
    return {"rmse_linear": rmse(pred, ref), "psnr_linear": psnr(pred, ref), "ssim_linear": ssim(pred, ref),
            "rmse_gamma": rmse(gp, gr), "psnr_gamma": psnr(gp, gr), "ssim_gamma": ssim(gp, gr)}
