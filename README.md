# 3D Gaussian Splatting — from-scratch optimization on top of gsplat

A reimplementation of the optimization logic from **"3D Gaussian Splatting for
Real-Time Radiance Field Rendering"** (Kerbl, Kopanas, Leimkühler, Drettakis —
ACM TOG 42(4), SIGGRAPH 2023), using [gsplat](https://github.com/nerfstudio-project/gsplat)
only as the differentiable rasterizer. Everything the paper contributes on the
optimization side — initialization from SfM points, the L1+SSIM loss, per-property
learning rates, adaptive density control (clone/split/prune/opacity-reset), and
progressive spherical-harmonics degree — is implemented here by hand.

Trained on my own captured photos, reconstructed with COLMAP, with full-resolution
training runs on Modal GPUs.

## Layout

| Path | Role |
|---|---|
| `src/colmap_loader.py` | Parse COLMAP binary output (cameras/images/points3D) |
| `src/cameras.py` | Camera intrinsics/extrinsics dataclass |
| `src/gaussians.py` | Gaussian model + initialization from sparse SfM points |
| `src/losses.py` | L1 + D-SSIM photometric loss |
| `src/densify.py` | Adaptive density control — the heart of the paper |
| `src/train.py` | Training loop: optimizer setup, LR schedule, SH progression |
| `scripts/sanity_render.py` | Render untrained Gaussians vs. a real photo |
| `modal_app.py` | Remote GPU training on Modal |
| `docs/plan.md` | Paper section → file map, phase plan, core vs. infra tags |
| `docs/writeup.md` | Final writeup + ablations |

## Setup

Managed with [uv](https://docs.astral.sh/uv/):

```sh
uv sync              # local deps (no gsplat — it needs CUDA)
uv sync --extra gpu  # on a CUDA machine, includes gsplat
```

COLMAP runs in-venv via `pycolmap` (full SfM pipeline: feature extraction,
matching, incremental mapping) — no system install needed.

See `docs/plan.md` for the phase-by-phase plan.
