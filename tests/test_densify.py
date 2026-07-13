"""CPU tests for the adaptive density control surgery (src/densify.py).

Run: uv run python tests/test_densify.py
"""

import numpy as np
import torch

from src.cameras import qvec_to_rotmat
from src.densify import DensityController, _quat_to_rotmat
from src.gaussians import GaussianModel, inverse_sigmoid
from src.train import build_optimizer

EXTENT = 10.0


def make_model(n: int = 200):
    xyz = np.random.randn(n, 3).astype(np.float64)
    rgb = np.random.randint(0, 255, (n, 3)).astype(np.uint8)
    g = GaussianModel.from_sfm_points(xyz, rgb)
    opt = build_optimizer(g, EXTENT)
    # One real step so Adam state exists before any surgery.
    (g.means.sum() + g.opacities.sum() + g.scales.sum() + g.quats.sum() + g.sh_coeffs.sum()).backward()
    opt.step()
    opt.zero_grad()
    return g, opt


def test_quat_to_rotmat_matches_numpy():
    q = torch.nn.functional.normalize(torch.randn(50, 4), dim=-1)
    for i in range(50):
        np.testing.assert_allclose(
            _quat_to_rotmat(q)[i].numpy(), qvec_to_rotmat(q[i].numpy()), atol=1e-6
        )


def test_clone_split_prune_census_and_optimizer_state():
    g, opt = make_model()
    ctrl = DensityController(len(g), torch.device("cpu"))
    ctrl.grad_accum[:15] = 1.0
    ctrl.num_obs[:15] = 1
    with torch.no_grad():
        g.log_scales[:10] = np.log(0.05)  # flagged + small -> clone
        g.log_scales[10:15] = np.log(0.5)  # flagged + big -> split
        g.opacity_logits[20] = inverse_sigmoid(torch.tensor(0.001))  # -> prune

    stats = ctrl.refine(600, g, opt, EXTENT)
    # 200 + 10 clones + 10 children - 5 parents - 1 transparent.
    assert stats == {"cloned": 10, "split": 5, "pruned": 6, "total": 214}, stats
    assert len(ctrl.grad_accum) == len(g)
    for group in opt.param_groups:
        p = group["params"][0]
        assert p.shape[0] == len(g)
        assert p is getattr(g, group["name"])
        assert opt.state[p]["exp_avg"].shape == p.shape


def test_size_prunes_gated_by_first_opacity_reset():
    g, opt = make_model()
    with torch.no_grad():
        g.log_scales[30] = np.log(2.0)  # above 0.1 * extent
    oversized = int((g.scales.max(dim=-1).values > 0.1 * EXTENT).sum())
    assert oversized >= 1

    # Before iteration 3000 the size prune must NOT fire.
    ctrl = DensityController(len(g), torch.device("cpu"))
    stats = ctrl.refine(600, g, opt, EXTENT)
    assert stats["pruned"] == 0

    # After 3000 it must fire, for exactly the oversized population.
    stats = ctrl.refine(3100, g, opt, EXTENT)
    assert stats["pruned"] == oversized, (stats, oversized)

    # Screen-size prune: one survivor with a huge historical radius.
    ctrl.max_radii[5] = 45.0
    stats = ctrl.refine(3200, g, opt, EXTENT)
    assert stats["pruned"] == 1


def test_opacity_reset_wipes_momentum_and_training_continues():
    g, opt = make_model()
    ctrl = DensityController(len(g), torch.device("cpu"))
    ctrl.refine(3000, g, opt, EXTENT)
    assert g.opacities.max() <= 0.01 + 1e-6
    assert opt.state[g.opacity_logits]["exp_avg"].abs().max() == 0
    (g.means.sum() + g.opacities.sum()).backward()
    opt.step()  # must not crash on the post-surgery state


def test_no_refinement_after_stop_iteration():
    g, opt = make_model()
    ctrl = DensityController(len(g), torch.device("cpu"))
    assert ctrl.refine(15_000, g, opt, EXTENT) is None


if __name__ == "__main__":
    torch.manual_seed(0)
    np.random.seed(0)
    for fn in [v for k, v in list(globals().items()) if k.startswith("test_")]:
        fn()
        print(f"ok  {fn.__name__}")
    print("all densification tests pass")
