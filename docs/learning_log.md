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

### 2026-07-13 — Photometric loss (Eq. 7) and the per-property optimizer (Phase 4)
**File(s):** `src/losses.py`, `src/train.py`
**Reference:** Paper §5.1, Eq. 7 (loss); §5.1 hyperparameters (per-property Adam groups, position LR schedule)

**What it does (plain language):** Loss is `(1−λ)·L1 + λ·(1−SSIM)`, λ=0.2 — L1 as the robust per-pixel workhorse, SSIM as a windowed structural term computed via a separable Gaussian blur reused three times (on the images, their squares, their product) plus the variance/covariance identities. The optimizer is six separate Adam parameter groups (one per Gaussian property), each with its own learning rate spanning three orders of magnitude; position is the only one scaled by scene extent and decayed exponentially over training, since it's the only property whose optimal step size is genuinely time-varying by design.

**What confused me initially:**
1. The C1/C2 stabilizing constants in SSIM — repeatedly reached for "prevents division by near-zero" as a general instinct, but got the concrete failure case wrong: guessed a solid-black-vs-solid-black comparison without C1/C2 would still evaluate to 1, when it's actually `0/0 = NaN`. Came up three separate times before it was pinned down precisely.
2. Conflated two different indexing mechanisms: "lockstep" (the six per-Gaussian *tensors* resizing together during clone/split/prune, from Phase 2) versus what the optimizer param groups' `"name"` key is actually for (letting code find "the means group" among the six *property groups*, independent of list order). These are unrelated mechanisms operating at different levels — one is about individual Gaussians, the other about property-type groups — and got merged into one answer.
3. Got the direction backwards on why position LR is scaled by scene extent: reasoned that an unscaled LR in a scene scaled 100× larger would cause Gaussians to "jump out of the scene" (overshoot). The actual failure in that direction is the opposite — an unscaled LR becomes proportionally too *small* for a larger scene, so positions move too little and geometry fails to converge in the fixed step budget. Overshoot is the failure mode for the *opposite* case (LR too large relative to a small scene).
4. Didn't have the mechanism for why `eps=1e-15` (vs. the framework default `1e-8`) matters for rarely-touched Gaussians — correctly guessed "over-weighted" but couldn't derive why without it being spelled out.
5. Didn't engage with the actual shape difference between exponential and linear LR decay at the schedule's midpoint — restated the general "settle over time" motivation instead of comparing the two curves concretely.

**How I resolved it:**
1. Without C1/C2: identical solid-black patches give μ=0, var=0, cov=0 on both images, so numerator `(0+0)(0+0)=0` and denominator `(0+0)(0+0)=0` — that's `0/0`, undefined, not 1. *With* C1/C2, the same computation gives `(0+C1)(0+C2) / (0+C1)(0+C2) = 1`, exactly the stable, correct answer. The constants don't just "help" — without them this specific case is a real NaN.
2. Lockstep = per-Gaussian bookkeeping, lives in `densify.py`, concerns N (the population size) growing/shrinking across six tensors together. `"name"` = per-property-group bookkeeping, lives in `train.py`, concerns finding 1 of 6 fixed groups inside `optimizer.param_groups`. Splitting or pruning a Gaussian never touches or needs the `"name"` mechanism at all.
3. Scene-extent scaling exists to keep the *effective, relative* step size constant regardless of the arbitrary units a point cloud happens to be captured in. Too-small relative LR (unscaled LR, large scene) → positions barely move, training doesn't converge in budget. Too-large relative LR (unscaled LR, tiny scene) → overshoot/instability. The two failure modes are opposite ends of the same axis, not interchangeable.
4. Adam's update is roughly `lr · m̂ / (√v̂ + eps)`. A rarely-visible Gaussian has mostly-zero gradients, so its running squared-gradient average (v̂) stays tiny. When `√v̂` is smaller than eps, eps dominates the denominator, capping the update at roughly `m̂ / eps` — a "large" eps (1e-8) artificially damps exactly the rare, real gradient signal these Gaussians depend on. Shrinking eps removes that artificial floor.
5. At the schedule's midpoint (t=0.5): exponential decay (`0.01^0.5`) has already dropped to 10% of its initial value; linear decay at the same point is still at ~50%. Exponential front-loads the settling so position is mostly stabilized well before training ends, letting color/opacity/density-control operate against a largely-fixed position field for most of the run — linear would still be swinging by half its original step size deep into training.

**Also worth logging: my own error, not the user's.** I told the user the hand-rolled-vs-torchmetrics SSIM discrepancy *grows* with image size; the actual numbers in the transcript *shrink* (3.6% → 0.77% → 0.28% as images get larger) — consistent with a border/padding-handling difference between implementations, since edge pixels are a shrinking fraction of the total as images grow. Worth remembering to verify a specific numeric trend before reasoning from it, even when narrating something that sounds obviously right.

**One-liner for a slide:** "Eq. 7 is 80% robust pixel loss, 20% structural loss — and every numerical safety constant in this file (C1/C2, eps) exists to stop a ratio from dividing by something that's legitimately zero in some region of the data, not to fix a bug."

---

### 2026-07-13 — Adaptive density control (Phase 5, `densify.py`)
**File(s):** `src/densify.py`, `tests/test_densify.py`
**Reference:** Paper §5.2, Fig. 4 (clone/split/prune/opacity reset)

**What it does (plain language):** Every 100 iterations, per-Gaussian accumulated screen-space gradients (converted from gsplat's pixel units into the paper's NDC units) are compared against a threshold. Small Gaussians above it get cloned; large ones get split into two smaller children (scale ÷1.6). Low-opacity and oversized Gaussians get pruned. Every 3000 iterations, all opacities get reset to force floaters to re-earn their existence. Verified by unit tests plus a diff against the official implementation, which caught two real bugs the tests alone hadn't.

**What confused me initially (two genuine inversions, not just imprecision):**
1. Got the clone-vs-split diagnosis backwards — described splitting a Gaussian as "counter-intuitive" and conflated which size/gradient combination maps to which remedy.
2. Got the opacity-reset-plus-momentum-wipe mechanism backwards — reasoned that leftover momentum after a reset would leave opacity "too small to grow," when the actual risk is the opposite: leftover momentum snaps opacity back *up*, undoing the reset within a few steps.

**Smaller gaps, not inversions:**
3. Explained *that* pixel-to-NDC conversion matters (units must match) but not *what specifically happens* if skipped — it's not an error, it's silent: unconverted gradients are ~W/2× too small, so they never cross the threshold and densification quietly never fires.
4. Named "optimizer surgery" correctly in general but not the two concrete failure modes it prevents (a hard shape-mismatch crash if skipped entirely, vs. silently erasing survivors' momentum too if handled by a crude full reset).
5. Didn't have a reason for why size-based pruning is gated to start only after the first opacity reset — hadn't connected that "large" alone isn't a reliable floater signal before that reset has had a chance to separate real floaters from legitimately large Gaussians.
6. Right general framing on diff-vs-test verification (technical vs. logic check) but hadn't connected *why* structurally: tests only catch violations of what you thought to write down; a diff catches undocumented, load-bearing details you didn't know existed at all.
7. Right symptom (overlap) for an overly gentle split factor, but not the sharper consequence: near-parent-sized children buy almost no real resolution, and since the region's gradient stays high, it triggers a runaway re-split cascade instead of ever resolving the original detail.

**How I resolved it (the two inversions, precisely):**
1. Small + high-gradient = under-reconstruction (a gap; clone duplicates in place so copies can drift apart and cover more area). Large + high-gradient = over-reconstruction (one blob smearing over needed local detail; split lets each child specialize). Neither is counter-intuitive — each is the matched remedy to its diagnosis. The actually-wrong version would be reversed: cloning an already-large smear, or splitting an already-small, isolated Gaussian.
2. Adam's momentum reflects the trajectory *before* the reset. If only the value is reset and momentum is left alone, the next update applies that leftover momentum and pushes opacity right back toward where it was — undoing the reset in a handful of steps. Wiping momentum alongside the value is what actually forces a fresh start.

**One-liner for a slide:** "Density control's two inversions taught the same lesson twice: a mechanism's *name* (clone/split, opacity reset) doesn't tell you the direction of the failure if you get the diagnosis or the momentum backwards — always trace which case triggers which remedy, explicitly, rather than pattern-matching on vocabulary."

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
