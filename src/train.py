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

from .densify import ABSGRAD_THRESHOLD, GRAD_THRESHOLD, DensityController
from .gaussians import GaussianModel
from .losses import photometric_loss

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


def render_view(
    g: GaussianModel, view, sh_degree: int, training: bool = False, absgrad: bool = False
):
    """One gsplat rasterization of the current model for one camera.

    Returns (image (H, W, 3), meta). During training, meta["means2d"] keeps
    its gradient after backward — that screen-space positional gradient is
    the densification signal (§5.2); without retain_grad() PyTorch frees it.
    """
    from gsplat import rasterization

    img, _, meta = rasterization(
        g.means,
        torch.nn.functional.normalize(g.quats, dim=-1),
        g.scales,
        g.opacities,
        g.sh_coeffs,  # (N, 16, 3); sh_degree selects the active bands
        view.viewmat[None],
        view.K[None],
        width=view.width,
        height=view.height,
        sh_degree=sh_degree,
        # Dense mode: meta tensors are (C, N, ...) over ALL Gaussians, so the
        # densification stats can index them directly. gsplat's default
        # packed=True returns only frustum-intersecting Gaussians plus an id
        # map — leaner, but indirect.
        packed=False,
        absgrad=absgrad,
    )
    if training:
        meta["means2d"].retain_grad()
    return img[0], meta


@torch.no_grad()
def evaluate_psnr(g: GaussianModel, views, sh_degree: int) -> float:
    """Mean PSNR over held-out views (render clamped to [0, 1])."""
    total = 0.0
    for view in views:
        img, _ = render_view(g, view, sh_degree)
        mse = (img.clamp(0, 1).permute(2, 0, 1) - view.image).square().mean()
        total += float(-10 * torch.log10(mse))
    return total / len(views)


def train(
    g: GaussianModel,
    optimizer: torch.optim.Adam,
    train_views: list,
    scene_extent: float,
    iterations: int,
    test_views: list | None = None,
    log_every: int = 200,
    eval_every: int = 1000,
    log=print,
    start_step: int = 1,
    ctrl: DensityController | None = None,
    checkpoint_every: int = 0,
    checkpoint_fn=None,  # called as checkpoint_fn(step, ctrl)
    absgrad: bool = False,
) -> list[dict]:
    """The §5.1/§5.2 loop. Per-iteration order matches the official code:
    backward -> accumulate stats -> densify/prune -> optimizer step.
    Quirk inherited from the official loop: on surgery steps the freshly
    rebuilt tensors have no .grad yet, so Adam skips them — that iteration
    only funds the densification statistics.
    """
    device = g.means.device
    if ctrl is None:
        ctrl = DensityController(len(g), device)
    grad_threshold = ABSGRAD_THRESHOLD if absgrad else GRAD_THRESHOLD
    history = []
    order = torch.randperm(len(train_views))
    ema_loss = None

    for step in range(start_step, iterations + 1):
        if (step - 1) % len(train_views) == 0:
            order = torch.randperm(len(train_views))  # reshuffle each epoch
        view = train_views[order[(step - 1) % len(train_views)]]

        update_position_lr(optimizer, step, scene_extent)
        sh_deg = sh_degree_at(step)

        img, meta = render_view(g, view, sh_deg, training=True, absgrad=absgrad)
        loss = photometric_loss(img.permute(2, 0, 1), view.image)
        loss.backward()

        with torch.no_grad():
            ctrl.accumulate(meta, view.width, view.height, absgrad=absgrad)
            stats = ctrl.refine(step, g, optimizer, scene_extent, grad_threshold=grad_threshold)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        ema_loss = float(loss) if ema_loss is None else 0.98 * ema_loss + 0.02 * float(loss)
        if stats or step % log_every == 0 or step == iterations:
            entry = {"step": step, "loss": round(ema_loss, 4), "gaussians": len(g), "sh": sh_deg}
            if stats:
                entry.update(stats)
            if test_views and (step % eval_every == 0 or step == iterations):
                entry["psnr"] = round(evaluate_psnr(g, test_views, sh_deg), 2)
            history.append(entry)
            if step % log_every == 0 or step == iterations or "psnr" in entry:
                log(str(entry))
        if checkpoint_every and checkpoint_fn and step % checkpoint_every == 0:
            checkpoint_fn(step, ctrl)
    return history
