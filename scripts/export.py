"""Export a training checkpoint to .ply in the standard 3DGS viewer layout.

[infra] Phase 9 — see docs/plan.md.

Usage: uv run python scripts/export.py <checkpoint.pt> <out.ply>

Layout matches the official implementation's save_ply (raw parameter values:
log scales, logit opacity, unnormalized wxyz quaternions, channel-major
f_rest), which is what SuperSplat / web splat viewers parse.
"""

import sys

import numpy as np
import torch
from plyfile import PlyData, PlyElement


def export_ply(checkpoint_path: str, out_path: str) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m = ckpt["model"]
    n = m["means"].shape[0]

    f_dc = m["sh_dc"].transpose(1, 2).flatten(1).numpy()  # (N, 3)
    f_rest = m["sh_rest"].transpose(1, 2).flatten(1).numpy()  # (N, 45)

    names = (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(f_dc.shape[1])]
        + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )
    data = np.concatenate(
        [
            m["means"].numpy(),
            np.zeros((n, 3), dtype=np.float32),  # normals, unused
            f_dc,
            f_rest,
            m["opacity_logits"].numpy()[:, None],
            m["log_scales"].numpy(),
            m["quats"].numpy(),
        ],
        axis=1,
    ).astype(np.float32)

    vertices = np.rec.fromarrays(data.T, names=names, formats=["f4"] * len(names))
    PlyData([PlyElement.describe(vertices, "vertex")]).write(out_path)
    print(f"wrote {n:,} Gaussians to {out_path}")


if __name__ == "__main__":
    export_ply(sys.argv[1], sys.argv[2])
