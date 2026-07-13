"""Adaptive density control — the heart of the paper.

[core] Phase 5 — paper §5.2, Fig. 4. Accumulate positional gradients; clone
small under-reconstructing Gaussians, split large over-reconstructing ones,
prune low-opacity/oversized ones, periodically reset opacity to kill floaters.
See docs/plan.md.
"""
