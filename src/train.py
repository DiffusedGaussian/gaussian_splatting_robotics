"""Training: per-property learning rates, position-LR decay, SH progression.

[core] Phases 4-5 — paper §5.1.

Every Gaussian property gets its own Adam param group because their scales
differ by orders of magnitude (opacity 5e-2 vs sh_rest 1.25e-4). Position is
the only parameter in world units, so its LR is multiplied by the scene
extent and decayed exponentially (x0.01 over training): coarse geometric
moves early, sub-pixel settling late. Adam eps is 1e-15 — most Gaussians
receive tiny gradients (visible in few pixels) and the default 1e-8 would
damp their updates.
"""

from __future__ import annotations

import torch

from .gaussians import GaussianModel

# Learning rates from the official implementation (§5.1 hyperparameters).
LR_MEANS = 1.6e-4  # x scene_extent, decayed to x0.01 of itself
LR_SH_DC = 2.5e-3
LR_SH_REST = LR_SH_DC / 20  # view-dependence learns slowly (overfit guard)
LR_OPACITY = 5e-2
LR_SCALES = 5e-3
LR_QUATS = 1e-3

POSITION_LR_DECAY = 0.01  # final/initial ratio
MAX_STEPS = 30_000

SH_UPGRADE_EVERY = 1_000  # unlock one SH band per 1000 iters: 0 -> 1 -> 2 -> 3


def sh_degree_at(step: int, max_degree: int = 3) -> int:
    """§5.1: view-dependence is granted gradually, so geometry must settle
    before higher SH bands have the capacity to explain errors away."""
    return min(step // SH_UPGRADE_EVERY, max_degree)


def build_optimizer(g: GaussianModel, scene_extent: float) -> torch.optim.Adam:
    groups = [
        {"params": [g.means], "lr": LR_MEANS * scene_extent, "name": "means"},
        {"params": [g.sh_dc], "lr": LR_SH_DC, "name": "sh_dc"},
        {"params": [g.sh_rest], "lr": LR_SH_REST, "name": "sh_rest"},
        # Group names must equal model attribute names: densification surgery
        # (densify.py) uses them to write resized tensors back via setattr.
        {"params": [g.opacity_logits], "lr": LR_OPACITY, "name": "opacity_logits"},
        {"params": [g.log_scales], "lr": LR_SCALES, "name": "log_scales"},
        {"params": [g.quats], "lr": LR_QUATS, "name": "quats"},
    ]
    return torch.optim.Adam(groups, eps=1e-15)


def position_lr(step: int, scene_extent: float) -> float:
    """Exponential interpolation from lr_init to lr_init * decay."""
    t = min(step / MAX_STEPS, 1.0)
    return LR_MEANS * scene_extent * POSITION_LR_DECAY**t


def update_position_lr(optimizer: torch.optim.Adam, step: int, scene_extent: float):
    for group in optimizer.param_groups:
        if group["name"] == "means":
            group["lr"] = position_lr(step, scene_extent)
