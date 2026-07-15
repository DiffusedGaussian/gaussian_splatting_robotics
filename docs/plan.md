# Project plan — paper → file map

Paper: *3D Gaussian Splatting for Real-Time Radiance Field Rendering*,
Kerbl, Kopanas, Leimkühler, Drettakis. ACM TOG 42(4), SIGGRAPH 2023.
Rasterizer: gsplat (we do NOT reimplement Section 6 / the CUDA rasterizer).

**core** = paper logic, explained before it's built, understood deeply.
**infra** = plumbing, built without ceremony.

## Paper section → file → category

| Paper concept | Section/Eq. | File | Category |
|---|---|---|---|
| SfM point → Gaussian init (NN-distance scale, SH-DC color, fixed opacity) | §5.1 | `src/gaussians.py` | core |
| Covariance as scale+rotation parameterization | §4, Eq. 6 | `src/gaussians.py` (params) / gsplat (math) | core (concept) |
| L1 + D-SSIM loss, λ = 0.2 | §5.1, Eq. 7 | `src/losses.py` | core |
| Per-property learning rates, exponential position-LR decay | §5.1 | `src/train.py` | core |
| Adaptive density control: clone / split / prune / opacity reset | §5.2, Fig. 4 | `src/densify.py` | core — the heart |
| Progressive SH degree (0 → 3, step every N iters) | §5.1 | `src/train.py` | core |
| Held-out eval: PSNR / SSIM / LPIPS | §7 | `scripts/evaluate.py` | core (methodology) |
| COLMAP binary parsing | — | `src/colmap_loader.py` | infra |
| Camera dataclass, world↔view transforms | — | `src/cameras.py` | infra |
| Untrained-render sanity check | — | `modal_app.py::render_untrained` | infra |
| Modal image/volume/GPU function | — | `modal_app.py` | infra |
| .ply / .splat export | — | `scripts/export.py` | infra |

## Phases

- **Phase 0 — Setup** [infra]: uv env, Modal auth (workspace `alessandroleone894`). Dataset decision: use **Tanks & Temples "truck"** (from the paper's own eval set, PSNR 25.19 @ 30k to benchmark against) instead of own photos — INRIA ships it pre-COLMAP'd, so no SfM run needed. pycolmap stays in the venv for future own-capture use.
- **Phase 1 — Data pipeline** [infra]: `colmap_loader.py` (binary parsers), `cameras.py` (Camera/Scene, every-8th test split). Verified on truck: 219 train / 32 test cams, 136k sparse points.
- **Phase 2 — Gaussian initialization** [core]: `gaussians.py`.
- **Phase 3 — Render sanity check** [infra]: untrained Gaussians through gsplat for one camera vs. real photo.
- **Phase 4 — Loss + optimizer** [core]: `losses.py` + per-property LRs in `train.py`.
- **Phase 5 — Adaptive density control** [core]: `densify.py` + SH progression.
- **Phase 6 — Local debug run** [mixed]: small downsampled scene; loss drops, renders sharpen, Gaussian count grows then stabilizes.
- **Phase 7 — Modal wrapper** [learning — user requested mentor treatment]: `modal_app.py`. Partially done early: image (debian_slim + torch 2.4.1 cu124 + gsplat 1.5.3 prebuilt wheel pt24cu124/py3.10 — no CUDA toolkit, no compile), Volume, T4 smoke test passed. GPU economics: L40S ($1.95/h, 864GB/s) for training runs ≈ $1/run; T4/L4 for smoke tests; $30/mo free credits cover it. Remaining: dataset upload to Volume, train function.
- **Phase 8 — Full remote run** [infra].
- **Phase 9 — Eval, export, writeup** [core methodology / infra mechanics]: metrics, export, `docs/writeup.md`, ≥1 ablation (densification on vs. off).

## Status

- [x] Phase 0
- [x] Phase 1
- [x] Phase 2
- [x] Phase 3
- [x] Phase 4
- [x] Phase 5
- [x] Phase 6 — 4k iters @ /4 res on L4: loss 0.149→0.052, PSNR 23.19 (paper full-run: 25.19), census 136k→588k, opacity-reset dynamics visible at step 3000
- [x] Phase 7
- [x] Phase 8 — 30k iters full res on L40S (~50 min): PSNR 24.46 vs paper 25.19 (-0.73 dB), census peak+freeze 2.42M at densify stop, checkpoint+resume via Volume
- [ ] Phase 9 — matched-protocol eval done (PSNR 24.89/SSIM 0.864/LPIPS 0.219 vs paper 25.19, downscale ratio bug fixed: float not integer factor). .ply export computed on Modal (566MB, 2.42M Gaussians) but local download interrupted by poor connection — re-run `modal run modal_app.py::run_export` to fetch, no recompute needed. .glb (KHR_gaussian_splatting RC spec) export path built + unit-tested, not yet run against the real checkpoint. Ablation (absgrad) wired but not launched. Writeup not started.
