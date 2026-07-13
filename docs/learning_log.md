# Learning Log

*Living document for this project. Populated as concepts get built and understood, not written retroactively — the point is to capture what was genuinely unclear at the time and how it got resolved, since that's the material that actually holds up in an interview. See `docs/plan.md` for the paper-section → file map; this file is for the understanding itself, especially the parts that took a second pass to land.*

## How to use this file

- One entry per concept or milestone, not per commit.
- Weight the "what confused me" and "how I resolved it" fields more heavily than "what it does" — getting something right on the first try isn't very interesting to log; getting it wrong first and correcting it precisely is.
- Don't retroactively clean up old entries to look smarter. The correction *is* the content.

## Entry template

```
### [Date] — <Concept>
**File(s):**
**Reference:**
**What it does (plain language):**
**What confused me initially:**
**How I resolved it:**
**One-liner for a slide:**
```

---

## Entries

### 2026-07-13 — Modal deployment model (functions-not-machines, layer caching, prebuilt wheels, cost-per-run)
**File(s):** `modal_app.py`
**Reference:** Modal docs (`modal.com/docs/guide/gpu`, `modal.com/docs/examples/long-training`) — infra, not paper content, but explicitly in scope per this project's goal of understanding production 3D/ML deployment, not just the algorithm.

**What it does (plain language):** Modal functions are declared, not provisioned — a decorator states the image and hardware a function needs, and Modal builds/tears down the container per invocation. `modal run` imports the file twice: once locally to plan (discover functions, images, resources), once remotely to actually execute — which is why `import gsplat` has to live inside the function body rather than at the top of the file, since gsplat needs CUDA and doesn't exist on the local Mac. Images are built as content-addressed, cached layers, so ordering slow/stable installs (torch) before fast-changing ones means the expensive layer is built once and never touched again. gsplat ships prebuilt wheels tied to an exact torch+CUDA combination (`pt24cu124`), and torch's own `cu124` wheels bundle the CUDA runtime — so there's no toolkit install, no `nvcc`, no compilation anywhere in the pipeline. GPU choice is driven by cost-per-run, not cost-per-hour: 3DGS is memory-bandwidth-bound (lots of small per-Gaussian reads/writes, not big matmuls), so L40S (~864 GB/s, ~$1/run) is the training pick, and a T4 (~320 GB/s, pennies) is the right choice purely for a smoke test that just needs to prove the stack works.

**What confused me initially:**
1. On the "why memory-bandwidth-bound" question, I explained *that* 3DGS has to keep a lot of Gaussians in memory, but didn't connect it to the actual implication: that a GPU with *more CUDA cores but similar bandwidth* buys nothing here, because the bottleneck isn't compute, it's data movement.
2. On the smoke test, I said it "needs all the packages" — true but incomplete. The real requirement is that it needs the *exact same version pins* as the production training image, not just the same packages present, because gsplat's compiled extension is ABI-locked to one specific torch+CUDA build.
3. On "why did we never install CUDA," I explained the two mechanisms (Modal's declarative image API; gsplat's prebuilt wheels) as separate facts but didn't fuse them into one story — they remove *two different moments* where a CUDA install would normally happen.

**How I resolved it:**
1. The formal name for this is **arithmetic intensity** — FLOPs per byte moved from memory. LLM matmuls have high arithmetic intensity (compute-bound: more cores helps). 3DGS rasterization has low arithmetic intensity — lots of small per-Gaussian values, little compute per value (memory-bound: more cores idles waiting on memory; only bandwidth-per-dollar matters).
2. Prebuilt wheels are compiled binaries linked against a specific torch/CUDA ABI, not a generic build — so "same packages, different pins" is not actually the same environment, and a passing smoke test under different pins would validate nothing. The versions have to match byte-for-byte with what training will run.
3. Two separate layers, two separate fixes: "functions not machines" abstracts away the *environment/infrastructure* layer (you never provision a machine or install a system CUDA toolkit — Modal's image API does it declaratively). "Prebuilt wheels" abstracts away the *compilation* layer (you never invoke `nvcc` yourself — the wheel is already a compiled binary). Together they cover both places CUDA installation would normally have to happen by hand.

**One-liner for a slide:** "Two different reasons we never touched CUDA: Modal's function model abstracts the machine, gsplat's prebuilt wheels abstract the compiler — infra and build-step, handled separately."

---

### 2026-07-13 — Gaussian representation, covariance parameterization, SH color, initialization (Phase 2)
**File(s):** `src/gaussians.py`
**Reference:** Paper §4, Eq. 6 (covariance parameterization) and §5.1 (initialization, per-property setup)

**What it does (plain language):** A Gaussian is mean μ + covariance Σ (factored as R·S·Sᵀ·Rᵀ so it's always valid) + opacity + SH color. Position inits from the raw SfM point, scale from local nearest-neighbor spacing, rotation identity, opacity at 0.1, color as the SfM RGB converted to the SH DC term only. Six separate parameter tensors, not one blob, so each can get its own learning rate and be resized independently during densification.

**What confused me initially:**
1. Called the density-control operations "merge" — the real set is clone / split / prune / periodic opacity reset. No merge step exists.
2. Understood SH avoids the PSD-style validity problem (unlike Σ/scale/opacity) but wanted real intuition for *why SH specifically* represents view-dependent color.
3. On "what if all SH degrees were active from iteration 0," reasoned color is the easier shortcut because it's "fewer parameters" than geometry — backwards. Full SH color is 48 numbers vs. 10 geometric ones; more parameters, not fewer.
4. On the DC-centering conversion `(rgb − 0.5) / C₀`, reasoned the `−0.5` pushes colors away from mid-gray for bigger gradients — backwards. It makes a zero coefficient decode *to* mid-gray, not away from it.
5. Didn't have the term "lockstep" defined — needed it spelled out concretely against the six parameter tensors and Adam's per-parameter state.
6. On constant-scale-everywhere, had the right direction (too big for dense regions, too small for sparse) but didn't connect it to the two concrete failure modes already established, and landed on "just slower" rather than "the sparse case may not self-correct with time alone."

**How I resolved it:**
1. Densification = clone (duplicate small, under-reconstructed Gaussians) + split (break large, over-reconstructed ones into two) + prune (delete near-transparent/oversized ones) + periodic opacity reset. No merge.
2. SH is a Fourier series defined on a sphere instead of a timeline. Degree 0 = one flat color from every angle (matte). Degree 1 adds simple one-sided gradients — 3 basis functions, one per spatial axis, so a gradient can point any direction in 3D. Degrees 2–3 add progressively tighter, more localized patterns — specular highlights are exactly this: a high-frequency angular pattern, same reason a Fourier series needs high frequencies to represent a sharp spike instead of a smooth wave. Basis count per degree is `2l+1` (1, 3, 5, 7) — the number of independent orientations a pattern of that complexity can take in 3D.
3. The real mechanism for the SH-shortcut failure: an under-optimized Gaussian can reduce photometric loss in one specific view by learning an aggressive, view-only color correction instead of moving to the correct position/shape. That fix doesn't need to generalize across views, so it's often a shorter gradient path than coordinating position+scale+rotation. Progressive SH unlocking denies the optimizer that shortcut until geometry has had time to stabilize.
4. The renderer's SH-to-color decode has a matching `+0.5` built in, specifically so the "rest" coefficients' natural zero-state (no additional angular effect yet) decodes to neutral gray instead of black — a much saner default for "no color information yet."
5. Lockstep = every per-Gaussian tensor (position, quat, scale, opacity, sh_dc, sh_rest) plus Adam's per-parameter optimizer state gets resized by the same amount, at the same time, during clone/split/prune — preserving one shared index across all of them.
6. A single global scale would produce both named failure modes at once, in different parts of the same scene: dense regions get oversized, overlapping ("mush") Gaussians; sparse regions get undersized, disconnected ones that may never receive meaningful gradient on their own — not just slower, potentially stuck without densification's rescue.

**One-liner for a slide:** "SH is a Fourier series on a sphere — degree 0 is flat color, each higher degree adds finer angular detail, and we unlock it progressively so the optimizer can't hide a geometry error behind 'the color just looks different from this angle.'"

---

## Presentation outline

*Fill in as entries accumulate — don't plan this up front.*

- [ ] Framing: reconstruction (SfM/GS) vs. generative (diffusion) — why this is the bridge project
- [ ] What a Gaussian is / how the scene gets represented
- [ ] Initialization
- [ ] The optimization loop (loss, per-parameter learning rates)
- [ ] Adaptive density control — the paper's actual contribution
- [ ] Getting it onto Modal / production considerations (arithmetic intensity, ABI-locked wheels, layer caching)
- [ ] Results, failure modes, what broke
- [ ] Where this goes next (LiDAR-conditioned GS, SLAM)

## Open questions parking lot

*Things not fully understood yet — park here, don't let them block progress.*

-
