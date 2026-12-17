"""Warmup-cosine learning rate schedule for LeWM training runs (task 2.2 of `port-train`).

Ports the semantics of `stable_pretraining.optim.LinearWarmupCosineAnnealing`, which the
origin's `training/lightning.py::configure_optimizers` calls (2e5abcb), as a short local
function instead of adding the `stable_pretraining` dependency for one class (design
decision 2). It combines `torch.optim.lr_scheduler.LinearLR` (linear warmup from
`start_factor * base_lr` up to `base_lr`) with `CosineAnnealingLR` (cosine decay from
`base_lr` down to `end_lr`), switching at `peak_step` through `SequentialLR`.
"""

from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, LRScheduler, SequentialLR


def build_schedule(
    optimizer: Optimizer,
    total_steps: int,
    start_factor: float = 0.01,
    end_lr: float = 0.0,
    peak_step: float = 0.01,
) -> LRScheduler:
    """Build a linear-warmup, cosine-annealing schedule over `total_steps` optimizer steps.

    `peak_step` is the step at which warmup ends and annealing starts. A value below `1` is
    a fraction of `total_steps` (rounded down to an int step count); a value `>= 1` is taken
    as an absolute step count already.
    """
    if peak_step < 1:
        peak_step = int(peak_step * total_steps)
    peak_step = int(peak_step)

    warmup = LinearLR(optimizer, start_factor=start_factor, total_iters=peak_step)
    anneal = CosineAnnealingLR(optimizer, T_max=total_steps - peak_step, eta_min=end_lr)
    return SequentialLR(optimizer, [warmup, anneal], milestones=[peak_step])
