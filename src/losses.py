"""Photometric loss: (1 - lambda) * L1 + lambda * D-SSIM, lambda = 0.2.

[core] Phase 4 — paper §5.1, Eq. 7.

L1 gives constant-magnitude gradients (sharp, outlier-robust; its optimum
is the pixel-wise median). SSIM compares 11x11 patches on luminance,
contrast, and structure, rewarding correct local patterns even under small
photometric offsets. D-SSIM = 1 - SSIM.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """(1, 1, size, size) normalized 2D Gaussian, the SSIM patch weighting."""
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = (g / g.sum())[None, :]
    return (g.T @ g)[None, None]


def ssim(img_a: torch.Tensor, img_b: torch.Tensor) -> torch.Tensor:
    """Mean SSIM between two (C, H, W) images in [0, 1].

    Standard constants: C1 = (0.01·L)^2, C2 = (0.03·L)^2 with L = 1,
    stabilizing the ratios where means/variances approach zero.
    """
    c1, c2 = 0.01**2, 0.03**2
    a, b = img_a[None], img_b[None]  # (1, C, H, W)
    channels = a.shape[1]
    win = _gaussian_window().to(a.device, a.dtype).expand(channels, 1, -1, -1)

    # Local (Gaussian-weighted) statistics per pixel, per channel.
    blur = lambda x: F.conv2d(x, win, padding=5, groups=channels)
    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b

    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    return ssim_map.mean()


def photometric_loss(
    rendered: torch.Tensor, target: torch.Tensor, ssim_weight: float = 0.2
) -> torch.Tensor:
    """Eq. 7: (1 - lambda) * L1 + lambda * (1 - SSIM), images (C, H, W)."""
    l1 = (rendered - target).abs().mean()
    d_ssim = 1.0 - ssim(rendered, target)
    return (1.0 - ssim_weight) * l1 + ssim_weight * d_ssim
