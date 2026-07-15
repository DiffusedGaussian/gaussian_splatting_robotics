"""Adaptive density control — the heart of the paper.

[core] Phase 5 — paper §5.2, Fig. 4.

Every 100 iterations: Gaussians whose average screen-space positional
gradient exceeds a threshold are either cloned (small ones — geometry is
missing nearby) or split (large ones — one blob smears over detail).
Low-opacity and oversized Gaussians are pruned. Every 3000 iterations all
opacities are reset to <= 0.01 so floaters must re-earn their existence.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .gaussians import GaussianModel, inverse_sigmoid

# §5.2 hyperparameters (values from the official implementation).
GRAD_THRESHOLD = 2e-4  # tau_pos, in NDC units
# AbsGS (2024) ablation: summing |grad| per contributing pixel instead of the
# net (post-cancellation) gradient needs a ~4x higher bar, since the raw
# magnitude is larger before opposing contributions cancel. See docs/plan.md.
ABSGRAD_THRESHOLD = 8e-4
PERCENT_DENSE = 0.01  # clone below, split above this fraction of scene extent
SPLIT_SCALE_DOWN = 1.6  # phi: children are parent-scale / 1.6
N_SPLIT = 2  # children per split
MIN_OPACITY = 0.005  # prune below
MAX_WORLD_SIZE = 0.1  # prune above this fraction of scene extent
MAX_SCREEN_SIZE = 20  # px; prune if ever projected larger (floater killer)
RESET_OPACITY_TO = 0.01  # just above the prune bar: re-earn or die

WARMUP_ITERS = 500
DENSIFY_INTERVAL = 100
DENSIFY_STOP_ITER = 15_000
OPACITY_RESET_INTERVAL = 3_000


class DensityController:
    """Accumulates per-Gaussian screen-space gradient norms between
    densification steps and performs the clone/split/prune surgery."""

    def __init__(self, num_gaussians: int, device: torch.device):
        self.grad_accum = torch.zeros(num_gaussians, device=device)
        self.num_obs = torch.zeros(num_gaussians, device=device)
        # Largest radius (px) each Gaussian has ever projected to, for the
        # screen-size prune.
        self.max_radii = torch.zeros(num_gaussians, device=device)

    @torch.no_grad()
    def accumulate(self, meta: dict, width: int, height: int, absgrad: bool = False) -> None:
        """Call after loss.backward(). Needs meta["means2d"].retain_grad()
        to have been called before backward.

        absgrad=True reads meta["means2d"].absgrad instead of .grad: gsplat
        accumulates |grad| per contributing pixel during its backward pass,
        before opposing per-pixel gradients on a large Gaussian can cancel
        each other out in the ordinary sum. Requires rasterization(...,
        absgrad=True) at render time (see render_view).
        """
        means2d = meta["means2d"]
        grads = (means2d.absgrad if absgrad else means2d.grad).squeeze(0)  # (N, 2), px
        # gsplat gradients are w.r.t. pixel coords; the paper threshold is in
        # NDC. x_pix = (x_ndc + 1) * W/2  =>  dL/dx_ndc = dL/dx_pix * W/2.
        scale = grads.new_tensor([width / 2, height / 2])
        radii = meta["radii"].squeeze(0).float()
        if radii.dim() > 1:  # newer gsplat: per-axis (N, 2) radii
            radii = radii.max(dim=-1).values
        visible = radii > 0
        self.grad_accum[visible] += (grads[visible] * scale).norm(dim=-1)
        self.num_obs[visible] += 1
        self.max_radii = torch.maximum(self.max_radii, radii)

    @torch.no_grad()
    def refine(
        self,
        step: int,  # 1-based, like the official loop
        model: GaussianModel,
        optimizer: torch.optim.Adam,
        scene_extent: float,
        grad_threshold: float = GRAD_THRESHOLD,
    ) -> dict[str, int] | None:
        """Call once per training step (after accumulate). Runs the §5.2
        schedule; returns surgery stats on the steps where it acts."""
        if step >= DENSIFY_STOP_ITER:
            return None

        stats = None
        if step > WARMUP_ITERS and step % DENSIFY_INTERVAL == 0:
            stats = _refine_step(
                self, model, optimizer, scene_extent,
                prune_by_size=step > OPACITY_RESET_INTERVAL,
                grad_threshold=grad_threshold,
            )
            # Population changed: statistics restart for the new census.
            device = self.grad_accum.device
            self.__init__(len(model), device)

        if step % OPACITY_RESET_INTERVAL == 0:
            reset_opacity(model, optimizer)

        return stats


# --- Optimizer surgery -------------------------------------------------------
# Clone/split/prune resize every parameter tensor, but Adam keeps per-element
# momentum (exp_avg, exp_avg_sq) keyed by the *tensor object*. So each edit
# must rebuild param + state together: zeros for newborns, indexed-down for
# survivors. Rebuilding the optimizer instead would erase all momentum every
# 100 steps; not resizing the state at all would crash.


def _edit_params(model: GaussianModel, optimizer: torch.optim.Adam, edit) -> None:
    """Apply edit(name, tensor) -> tensor to every param and its Adam state."""
    for group in optimizer.param_groups:
        name = group["name"]  # group names == model attribute names
        old = group["params"][0]
        new = torch.nn.Parameter(edit(name, old.data))
        state = optimizer.state.pop(old, None)
        if state is not None:
            state["exp_avg"] = edit(name, state["exp_avg"])
            state["exp_avg_sq"] = edit(name, state["exp_avg_sq"])
            optimizer.state[new] = state
        group["params"][0] = new
        setattr(model, name, new)


def append_gaussians(
    model: GaussianModel, optimizer: torch.optim.Adam, extras: dict[str, torch.Tensor]
) -> None:
    """Grow every parameter by extras[name]; newborn momentum starts at zero.

    Unlike pruning, params and momentum diverge here (values vs zeros), so
    this doesn't go through _edit_params.
    """
    for group in optimizer.param_groups:
        name = group["name"]
        old = group["params"][0]
        new = torch.nn.Parameter(torch.cat([old.data, extras[name]], dim=0))
        state = optimizer.state.pop(old, None)
        if state is not None:
            zeros = torch.zeros_like(extras[name])
            state["exp_avg"] = torch.cat([state["exp_avg"], zeros], dim=0)
            state["exp_avg_sq"] = torch.cat([state["exp_avg_sq"], zeros], dim=0)
            optimizer.state[new] = state
        group["params"][0] = new
        setattr(model, name, new)


def keep_gaussians(
    model: GaussianModel, optimizer: torch.optim.Adam, keep: torch.Tensor
) -> None:
    """Drop pruned Gaussians; survivors keep their Adam momentum."""
    _edit_params(model, optimizer, lambda name, t: t[keep])


# --- Clone and split (Fig. 4) ------------------------------------------------


def _quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) wxyz unit quaternions -> (N, 3, 3) rotation matrices."""
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def _clone_extras(model: GaussianModel, mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Under-reconstruction: exact in-place duplicates. (The paper text says
    'moved along the positional gradient', but the official code duplicates
    in place — per-copy gradient noise separates the twins on its own.)"""
    return {
        name: getattr(model, name).data[mask].clone()
        for name in ("means", "quats", "log_scales", "opacity_logits", "sh_dc", "sh_rest")
    }


def _split_extras(model: GaussianModel, mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Over-reconstruction: N_SPLIT children sampled from the parent's own
    distribution, scales / SPLIT_SCALE_DOWN. Parents must be pruned after."""
    scales = model.scales.detach()[mask]  # (n, 3) activated
    quats = F.normalize(model.quats.data[mask], dim=-1)
    rot = _quat_to_rotmat(quats)  # (n, 3, 3)

    # Offsets ~ N(0, S^2) in the parent's local frame, rotated to world.
    local = torch.randn(N_SPLIT, mask.sum(), 3, device=scales.device) * scales
    world = torch.einsum("nij,knj->kni", rot, local) + model.means.data[mask]

    rep = lambda t: t[mask].repeat(N_SPLIT, *([1] * (t.dim() - 1)))
    return {
        "means": world.reshape(-1, 3),
        "quats": rep(model.quats.data),
        "log_scales": torch.log(scales / SPLIT_SCALE_DOWN).repeat(N_SPLIT, 1),
        "opacity_logits": rep(model.opacity_logits.data),
        "sh_dc": rep(model.sh_dc.data),
        "sh_rest": rep(model.sh_rest.data),
    }


@torch.no_grad()
def reset_opacity(model: GaussianModel, optimizer: torch.optim.Adam) -> None:
    """Clamp all opacities to <= RESET_OPACITY_TO — just above the prune bar,
    so floaters must re-earn opacity before the next prune or die.

    Adam's momentum for opacity is zeroed too: exp_avg still remembers each
    Gaussian's pre-reset opacity trend and would undo the reset in a few
    steps otherwise.
    """
    clamped = inverse_sigmoid(model.opacities.clamp(max=RESET_OPACITY_TO))
    for group in optimizer.param_groups:
        if group["name"] != "opacity_logits":
            continue
        old = group["params"][0]
        new = torch.nn.Parameter(clamped)
        state = optimizer.state.pop(old, None)
        if state is not None:
            state["exp_avg"] = torch.zeros_like(state["exp_avg"])
            state["exp_avg_sq"] = torch.zeros_like(state["exp_avg_sq"])
            optimizer.state[new] = state
        group["params"][0] = new
        model.opacity_logits = new


def _refine_step(
    ctrl: "DensityController",
    model: GaussianModel,
    optimizer: torch.optim.Adam,
    scene_extent: float,
    prune_by_size: bool,
    grad_threshold: float = GRAD_THRESHOLD,
) -> dict[str, int]:
    """One densify+prune cycle: Fig. 4 fork, then cleanup, in one surgery pass."""
    avg_grad = ctrl.grad_accum / ctrl.num_obs.clamp(min=1)
    flagged = avg_grad >= grad_threshold
    big = model.scales.detach().max(dim=-1).values > PERCENT_DENSE * scene_extent
    clone_mask = flagged & ~big
    split_mask = flagged & big

    n_before = len(model)
    if flagged.any():
        clone, split = _clone_extras(model, clone_mask), _split_extras(model, split_mask)
        append_gaussians(
            model, optimizer, {k: torch.cat([clone[k], split[k]]) for k in clone}
        )

    # One keep-mask over the grown model: drop split parents (replaced by
    # their children) and transparent Gaussians. Size prunes only activate
    # after the first opacity reset (official gating) — before that, large
    # Gaussians are still load-bearing scene coverage.
    keep = torch.ones(len(model), dtype=torch.bool, device=ctrl.grad_accum.device)
    keep[:n_before] &= ~split_mask
    keep &= model.opacities.detach() >= MIN_OPACITY
    if prune_by_size:
        keep &= model.scales.detach().max(dim=-1).values <= MAX_WORLD_SIZE * scene_extent
        keep[:n_before] &= ctrl.max_radii <= MAX_SCREEN_SIZE  # newborns exempt
    keep_gaussians(model, optimizer, keep)

    return {
        "cloned": int(clone_mask.sum()),
        "split": int(split_mask.sum()),
        "pruned": int((~keep).sum()),
        "total": len(model),
    }
