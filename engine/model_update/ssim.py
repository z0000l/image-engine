"""Structural similarity (Wang et al. 2004) with numpy only: 11x11 Gaussian window, sigma 1.5, on luminance."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

K1, K2, DYNAMIC_RANGE = 0.01, 0.03, 255.0


def gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def _filter(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Separable 'valid' convolution."""
    rows = sliding_window_view(image, len(kernel), axis=0) @ kernel
    return sliding_window_view(rows, len(kernel), axis=1) @ kernel


def luminance(pixels: np.ndarray) -> np.ndarray:
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.ndim == 2:
        return pixels
    return pixels[..., :3] @ np.array([0.299, 0.587, 0.114])


def ssim(a, b, size: int = 11, sigma: float = 1.5) -> float:
    x, y = luminance(a), luminance(b)
    if x.shape != y.shape:
        raise ValueError(f"image sizes differ: {x.shape} vs {y.shape}")
    if min(x.shape) < size:
        raise ValueError("images are smaller than the SSIM window")
    kernel = gaussian_kernel(size, sigma)
    mu_x, mu_y = _filter(x, kernel), _filter(y, kernel)
    var_x = _filter(x * x, kernel) - mu_x**2
    var_y = _filter(y * y, kernel) - mu_y**2
    cov = _filter(x * y, kernel) - mu_x * mu_y
    c1, c2 = (K1 * DYNAMIC_RANGE) ** 2, (K2 * DYNAMIC_RANGE) ** 2
    index = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / ((mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2))
    return float(index.mean())


def ssim_files(path_a, path_b) -> float:
    from PIL import Image

    with Image.open(path_a) as a, Image.open(path_b) as b:
        return ssim(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))
