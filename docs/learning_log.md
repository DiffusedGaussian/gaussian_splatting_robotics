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
