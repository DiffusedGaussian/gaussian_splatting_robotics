"""Training loop: per-property learning rates (exponential position-LR decay),
progressive SH degree (0 -> 3), densification schedule, checkpointing.

[core] Phases 4-5 for the LR/SH decisions; loop mechanics are plumbing.
Paper §5.1. See docs/plan.md.
"""
