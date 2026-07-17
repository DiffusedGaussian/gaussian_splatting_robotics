# Handover — resume here

Last updated: 2026-07-15, mid Phase 9. Git: `main` @ `3c37e58`, tree clean.
Modal workspace: `alessandroleone894`. Volume `gaussian-splatting-data` currently
holds `truck/` (scene data) and `checkpoints/full_run.pt` (566MB, 2.42M
Gaussians, the Phase 8 baseline) — no ablation checkpoint yet.

See `docs/plan.md` for the full phase-by-phase history and file map. This doc
is just "what to do next," kept separate so it can be replaced each session
without losing the permanent plan record.

## Confirmed results (don't recompute — just re-read/re-download)

| Metric | Native res (Phase 8) | Matched 1600px protocol (Phase 9) | Paper (Table 1, truck) |
|---|---|---|---|
| PSNR | 24.46 | **24.89** | 25.19 |
| SSIM | — | 0.864 | — |
| LPIPS | — | 0.219 | — |
| Gaussians | 2,421,549 (frozen at densify-stop, step 15k) | same | ~2.5M (reported) |

The matched-protocol run is the one to quote — it fixed a real bug (see
"What broke" below) and the 0.30 dB gap is the honest number.

## What's done in Phase 9

- `src/evaluate.py` — PSNR/SSIM/LPIPS at the paper's 1600px-width-cap
  protocol. Verified correct.
- `src/export.py` — `.ply` (universal splat viewers) and `.glb` (Khronos
  `KHR_gaussian_splatting`, Release Candidate spec, unit-tested on synthetic
  data but never run against the real checkpoint).
- `src/densify.py` / `src/train.py` — `absgrad` (AbsGS) support fully wired
  as an opt-in flag. Not yet launched against the real scene.
- `modal_app.py` — `evaluate_checkpoint`, `export_checkpoint(fmt=ply|glb)`,
  `run_ablation_absgrad` entrypoints all exist and are callable.

## What broke and got fixed (context for anyone reading this cold)

`downscale_for_protocol` in `src/evaluate.py` originally picked the nearest
**integer** downscale factor (landed at 978px), not the paper's actual
protocol (resize to the closest width **≤ 1600px**, e.g. 1957→1600, an 18%
reduction). The integer version over-downscaled and produced PSNR 22.96 —
*lower* than the native-res number, which was the tell that something was
wrong (downscaling the target should raise PSNR, not lower it). Fixed by
returning the exact float ratio (`width / 1600`); `prepare_views`'s
`downscale` param already accepted floats, so no signature change was
needed there, just the ratio computation.

## Immediate next steps, in order

1. **Re-download the `.ply` export.** It already finished computing on
   Modal (no GPU cost, CPU-only container) — only the local download over a
   flaky train connection got killed. Just re-run:
   ```
   uv run modal run modal_app.py::run_export --checkpoint-name full_run.pt --fmt ply
   ```
   This re-fetches from the Volume; it does not recompute.

2. **Run the `.glb` export** the same way, once on solid connection:
   ```
   uv run modal run modal_app.py::run_export --checkpoint-name full_run.pt --fmt glb
   ```
   Honest caveat to keep in the writeup: `KHR_gaussian_splatting` is
   Release-Candidate, not ratified — no mainstream viewer (three.js,
   Babylon, model-viewer) renders it yet as of this writing. Framed as
   forward-looking, not as "here's how to view your splat today."

3. **Launch the absgrad ablation** (~$0.50-1, ~20 min on L40S, same shape as
   Phase 8):
   ```
   uv run modal run modal_app.py::run_ablation_absgrad
   ```
   Writes to `output/ablation_absgrad/` locally and
   `checkpoints/ablation_absgrad.pt` on the Volume — never touches the
   Phase 8 baseline. Compare against baseline on: final PSNR, Gaussian
   census curve (does absgrad's ~4x higher threshold produce a
   meaningfully different growth trajectory?), and whether it closes any
   of the remaining 0.30 dB gap to the paper.

4. **Also worth running once ablation is in:** `run_evaluate` against
   `ablation_absgrad.pt` for a same-protocol PSNR/SSIM/LPIPS comparison:
   ```
   uv run modal run modal_app.py::run_evaluate --checkpoint-name ablation_absgrad.pt
   ```

5. **Writeup** (`docs/writeup.md`, currently a TODO stub): paper-concept →
   file map (already in `docs/plan.md`, just needs prose), the two
   render-comparison images already in `output/sanity/` and `output/full/`,
   the metrics table above, the ablation result once step 3-4 land, and the
   downscale-bug story above as a "here's how reproduction protocol details
   matter" anecdote — genuinely a good interview story on its own.

## Standing conventions (see memory for full rationale)

- No `requirements.txt` — `uv add`/`uv sync` only.
- No submodule/vendoring of the official 3DGS repo — implement from the
  paper ourselves, verify decisions against official source read-only
  (scratchpad curl, never committed).
- Modal: torch/gsplat pinned to `pt24cu124`/py3.10 remotely; local venv
  stays on py3.11/torch 2.13 since gsplat never runs locally (no CUDA on
  this Mac). `gpu` extra in `pyproject.toml` is for the Modal image only.
- Mentor-mode scope: Modal/deployment pieces get the same explain-then-build
  treatment as paper-core files, per explicit user request.
