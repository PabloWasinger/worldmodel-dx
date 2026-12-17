"""Task 2.2 (`port-train`): the warmup-cosine schedule matches its closed form.

Ports the semantics of `stable_pretraining.optim.LinearWarmupCosineAnnealing` (the
function the origin's `training/lightning.py::configure_optimizers` calls, 2e5abcb) without
adding the `stable_pretraining` dependency for one class (design decision 2). That function
combines `torch.optim.lr_scheduler.LinearLR` (warmup) and `CosineAnnealingLR` (annealing)
through `SequentialLR`, switching at `milestones=[peak_step]`. This test checks the resulting
per-step learning rate against the two schedulers' own closed forms
(`LinearLR._get_closed_form_lr`, `CosineAnnealingLR._get_closed_form_lr`) at step 0 (warmup
start), the peak step (end of warmup / start of annealing), the midpoint of annealing, and
the last step, instead of trusting `build_schedule`'s own internal wiring.
"""

from __future__ import annotations

import math

import pytest
import torch

from worldmodel_dx.train.schedule import build_schedule

_BASE_LR = 1.0
_TOTAL_STEPS = 100
_PEAK_STEP = 10
_START_FACTOR = 0.01
_END_LR = 0.0


def _closed_form_warmup(step: int) -> float:
    """`LinearLR._get_closed_form_lr` with `end_factor=1.0` (the scheduler's default)."""
    return _BASE_LR * (_START_FACTOR + (1.0 - _START_FACTOR) * min(_PEAK_STEP, step) / _PEAK_STEP)


def _closed_form_cosine(step: int) -> float:
    """`CosineAnnealingLR._get_closed_form_lr`, `last_epoch` counted from the peak step."""
    tau = step - _PEAK_STEP
    t_max = _TOTAL_STEPS - _PEAK_STEP
    return _END_LR + (_BASE_LR - _END_LR) * (1 + math.cos(math.pi * tau / t_max)) / 2


def _lrs_by_step(peak_step: float = _PEAK_STEP) -> list[float]:
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=_BASE_LR)
    scheduler = build_schedule(
        optimizer,
        total_steps=_TOTAL_STEPS,
        start_factor=_START_FACTOR,
        end_lr=_END_LR,
        peak_step=peak_step,
    )
    lrs = [optimizer.param_groups[0]["lr"]]
    for _ in range(1, _TOTAL_STEPS):
        optimizer.step()
        scheduler.step()
        lrs.append(optimizer.param_groups[0]["lr"])
    return lrs


@pytest.fixture(scope="module")
def lrs() -> list[float]:
    return _lrs_by_step()


def test_step_zero_is_warmup_start(lrs: list[float]) -> None:
    assert lrs[0] == pytest.approx(_closed_form_warmup(0))
    assert lrs[0] == pytest.approx(_BASE_LR * _START_FACTOR)


def test_peak_step_reaches_base_lr(lrs: list[float]) -> None:
    assert lrs[_PEAK_STEP] == pytest.approx(_closed_form_warmup(_PEAK_STEP))
    assert lrs[_PEAK_STEP] == pytest.approx(_closed_form_cosine(_PEAK_STEP))
    assert lrs[_PEAK_STEP] == pytest.approx(_BASE_LR)


def test_mid_annealing_matches_cosine_closed_form(lrs: list[float]) -> None:
    mid = _PEAK_STEP + (_TOTAL_STEPS - _PEAK_STEP) // 2
    assert lrs[mid] == pytest.approx(_closed_form_cosine(mid))


def test_last_step_matches_cosine_closed_form(lrs: list[float]) -> None:
    last = _TOTAL_STEPS - 1
    assert lrs[last] == pytest.approx(_closed_form_cosine(last))
    assert lrs[last] < lrs[_PEAK_STEP]


def test_peak_step_given_as_fraction_resolves_like_int_peak_step() -> None:
    fractional = _lrs_by_step(peak_step=_PEAK_STEP / _TOTAL_STEPS)
    integer = _lrs_by_step(peak_step=_PEAK_STEP)
    assert fractional == pytest.approx(integer)
