"""GPU-resident training views: images + camera tensors, optionally downscaled.

[infra] Phase 6 — see docs/plan.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .cameras import Camera


@dataclass
class View:
    name: str
    width: int
    height: int
    viewmat: torch.Tensor  # (4, 4) world-to-camera, float32, on device
    K: torch.Tensor  # (3, 3) intrinsics matching the (down)scaled image
    image: torch.Tensor  # (3, H, W) float32 in [0, 1], on device


def prepare_views(
    cameras: list[Camera], device: torch.device, downscale: float = 1
) -> list[View]:
    views = []
    for cam in cameras:
        img = cv2.cvtColor(cv2.imread(str(cam.image_path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        if downscale > 1:
            w, h = round(w / downscale), round(h / downscale)
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        K = cam.K.copy()
        K[0] *= w / cam.width
        K[1] *= h / cam.height
        views.append(
            View(
                name=cam.name,
                width=w,
                height=h,
                viewmat=torch.tensor(cam.viewmat, dtype=torch.float32, device=device),
                K=torch.tensor(K, dtype=torch.float32, device=device),
                image=torch.from_numpy(img).permute(2, 0, 1).float().div(255).to(device),
            )
        )
    return views
