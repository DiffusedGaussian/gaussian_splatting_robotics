"""Gaussian model: learnable parameters + initialization from sparse SfM points.

[core] Phase 2 — paper §5.1 (init) and §4/Eq. 6 (covariance parameterization).

The covariance Sigma is never stored directly: it is factored as
Sigma = R S S^T R^T (Eq. 6), with R a unit quaternion and S a diagonal scale.
Scales live in log-space (exp keeps radii positive) and opacity in logit
space (sigmoid keeps it in (0,1)), so the optimizer works unconstrained
while every parameter combination stays a valid Gaussian.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

# Zeroth-order SH basis constant: Y_00 = 1 / (2 sqrt(pi)).
SH_C0 = 0.28209479177387814


def rgb_to_sh_dc(rgb: torch.Tensor) -> torch.Tensor:
    """RGB in [0,1] -> degree-0 SH coefficient (centered so 0 = mid-gray)."""
    return (rgb - 0.5) / SH_C0


def inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.log(x / (1 - x))


def mean_neighbor_distance(xyz: np.ndarray, k: int = 3) -> np.ndarray:
    """Mean distance from each point to its k nearest neighbors, (N,)."""
    tree = cKDTree(xyz)
    # k+1 because the nearest "neighbor" of a point is itself (distance 0).
    dists, _ = tree.query(xyz, k=k + 1)
    return dists[:, 1:].mean(axis=1)


class GaussianModel(nn.Module):
    """All Gaussians of a scene, as flat (N, ...) parameter tensors.

    Each attribute is a separate nn.Parameter because the paper assigns each
    its own learning rate (§5.1) — they must remain distinct optimizer groups.
    """

    def __init__(
        self,
        means: torch.Tensor,  # (N, 3)
        quats: torch.Tensor,  # (N, 4) wxyz, normalized on use
        log_scales: torch.Tensor,  # (N, 3)
        opacity_logits: torch.Tensor,  # (N,)
        sh_dc: torch.Tensor,  # (N, 1, 3)  degree-0 color
        sh_rest: torch.Tensor,  # (N, 15, 3) degrees 1..3, zero at init
    ):
        super().__init__()
        self.means = nn.Parameter(means)
        self.quats = nn.Parameter(quats)
        self.log_scales = nn.Parameter(log_scales)
        self.opacity_logits = nn.Parameter(opacity_logits)
        self.sh_dc = nn.Parameter(sh_dc)
        self.sh_rest = nn.Parameter(sh_rest)

    def __len__(self) -> int:
        return self.means.shape[0]

    # Activated views — what the rasterizer consumes.
    @property
    def scales(self) -> torch.Tensor:
        return torch.exp(self.log_scales)

    @property
    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacity_logits)

    @property
    def sh_coeffs(self) -> torch.Tensor:
        """(N, 16, 3) — full SH tensor; the trainer slices by active degree."""
        return torch.cat([self.sh_dc, self.sh_rest], dim=1)

    @classmethod
    def from_sfm_points(
        cls,
        xyz: np.ndarray,  # (N, 3) sparse SfM points
        rgb: np.ndarray,  # (N, 3) uint8
        initial_opacity: float = 0.1,
        max_sh_degree: int = 3,
    ) -> "GaussianModel":
        """Paper §5.1 initialization: one Gaussian per SfM point."""
        n = xyz.shape[0]
        means = torch.from_numpy(xyz.astype(np.float32))

        # Isotropic scale from local point density (log-space).
        nn_dist = mean_neighbor_distance(xyz).astype(np.float32)
        log_scales = torch.log(torch.from_numpy(nn_dist))[:, None].repeat(1, 3)

        # Identity rotation: no orientation info in a point cloud.
        quats = torch.zeros(n, 4)
        quats[:, 0] = 1.0

        # Translucent start so gradients reach occluded Gaussians.
        opacity_logits = inverse_sigmoid(torch.full((n,), initial_opacity))

        # View-independent color: DC term from point RGB, higher orders zero.
        colors = torch.from_numpy(rgb.astype(np.float32) / 255.0)
        sh_dc = rgb_to_sh_dc(colors)[:, None, :]
        num_rest = (max_sh_degree + 1) ** 2 - 1
        sh_rest = torch.zeros(n, num_rest, 3)

        return cls(means, quats, log_scales, opacity_logits, sh_dc, sh_rest)
