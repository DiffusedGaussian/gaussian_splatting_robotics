"""Held-out evaluation: PSNR, SSIM, LPIPS against the paper's Table 3/1600px protocol.

[core: methodology] Phase 9 — see docs/plan.md.

The official implementation silently caps training/eval images at 1600px
width (see their `loadCam`) before any metric is computed. Our Phase 6-8
runs used the native 1957px truck frames, which is a harder problem than
the number in the paper measures. This function re-evaluates a checkpoint
with the matched protocol so the PSNR comparison is apples-to-apples.
"""

from __future__ import annotations

import lpips
import torch
from torchmetrics.functional.image import structural_similarity_index_measure as ssim_metric

from .cameras import load_scene
from .data import prepare_views
from .gaussians import GaussianModel
from .train import render_view, sh_degree_at

OFFICIAL_MAX_WIDTH = 1600


def downscale_for_protocol(width: int) -> float:
    """Exact downscale ratio landing at the official max-1600px-width cap.

    Not an integer factor: the official loader resizes to the closest width
    <= 1600 (e.g. 1957 -> 1600, an 18% reduction), not the nearest power-of-2
    or integer divisor (which would overshoot to 978px and under-report
    PSNR by throwing away far more resolution than the paper's protocol
    does). prepare_views's `downscale` divisor accepts any float.
    """
    return max(1.0, width / OFFICIAL_MAX_WIDTH)


@torch.no_grad()
def evaluate(checkpoint_path: str, scene_dir: str) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    g = GaussianModel(**{k: v.to(device) for k, v in ckpt["model"].items()})

    scene = load_scene(scene_dir)
    downscale = downscale_for_protocol(scene.test_cameras[0].width)
    test_views = prepare_views(scene.test_cameras, device, downscale)
    sh_degree = sh_degree_at(ckpt["step"])

    lpips_fn = lpips.LPIPS(net="vgg").to(device)
    totals = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
    for view in test_views:
        img, _ = render_view(g, view, sh_degree)
        pred = img.clamp(0, 1).permute(2, 0, 1)
        target = view.image

        mse = (pred - target).square().mean()
        totals["psnr"] += float(-10 * torch.log10(mse))
        totals["ssim"] += float(ssim_metric(pred[None], target[None], data_range=1.0))
        # LPIPS expects [-1, 1].
        totals["lpips"] += float(lpips_fn(pred[None] * 2 - 1, target[None] * 2 - 1))

    n = len(test_views)
    return {
        "gaussians": len(g),
        "downscale": downscale,
        "test_views": n,
        "psnr": totals["psnr"] / n,
        "ssim": totals["ssim"] / n,
        "lpips": totals["lpips"] / n,
    }
