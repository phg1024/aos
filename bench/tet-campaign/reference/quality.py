"""Image quality as 3D Gaussian Splatting reports it: PSNR, and SSIM with an
11 x 11 Gaussian window (sigma 1.5) and zero padding, averaged over the
image and its channels (3DGS utils/loss_utils.py). numpy and scipy only.

Images are float arrays in [0, 1], [H, W, 3]. A scene's score is the mean
of its per-image scores.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import correlate1d

WINDOW = 11
SIGMA = 1.5
C1 = 0.01 ** 2
C2 = 0.03 ** 2


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2))
    return math.inf if mse == 0.0 else -10.0 * math.log10(mse)


def gaussian_window(size: int = WINDOW, sigma: float = SIGMA) -> np.ndarray:
    x = np.arange(size, dtype=np.float64) - size // 2
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def _blur(x: np.ndarray, g: np.ndarray) -> np.ndarray:
    # Separable, zero padded, the output the input's size: conv2d with padding = WINDOW // 2.
    x = correlate1d(x, g, axis=0, mode="constant", cval=0.0)
    return correlate1d(x, g, axis=1, mode="constant", cval=0.0)


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The [H, W, C] SSIM map, zero padded."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError(f"want two [H, W, C] images of one shape, got {a.shape} and {b.shape}")
    g = gaussian_window()
    maps = []
    for c in range(a.shape[2]):
        x, y = a[..., c], b[..., c]
        mu_x, mu_y = _blur(x, g), _blur(y, g)
        sxx = _blur(x * x, g) - mu_x ** 2
        syy = _blur(y * y, g) - mu_y ** 2
        sxy = _blur(x * y, g) - mu_x * mu_y
        maps.append(((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2)))
    return np.stack(maps, axis=-1)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(ssim_map(a, b).mean())


def ssim_valid(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM over the pixels whose whole window lies inside the image: no padding.

    The loss uses it (as gsplat's example does); zero padding never reaches
    those pixels, so they are the padded map's interior.
    """
    r = WINDOW // 2
    return float(ssim_map(a, b)[r:-r, r:-r].mean())
