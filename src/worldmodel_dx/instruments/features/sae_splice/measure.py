"""`measure(base_real, splice_real, mean_ablation_real, random_splice_real) -> {"L_base",
"L_splice", "L_mean", "L_random_splice", "recovery", "recovery_status", "recovery_reason",
"random_recovery", "random_recovery_status", "random_recovery_reason"}` (design.md decision 7;
`specs/sae/spec.md` "Splice recovery instrument"): a pure function over the `real` one-step
prediction-error arrays of `features/sae_splice`'s own four `transitions` aliases that imports
no model, no environment and no Hydra.

Each alias's own `real` array holds one squared error per test transition (`core/artifacts/
transitions.py`); this function takes each array's mean, then reports
`recovery = (L_mean - L_splice) / (L_mean - L_base)` **unclipped** (Prisma observed more than
100% recovery, `docs/design/2026-09-27-features-saes-jspace.md` section 1, "Evaluación") --
never `min(recovery, 1.0)` or similar, the failure mode "a clipped recovery". The same formula
is reported again with `random_splice` in `L_splice`'s place (`random_recovery`), the SAE's own
random-dictionary control (design decision 4) -- `random_splice_real` is a *distinct* array
from `splice_real`, produced by `with_sae_splice_entry_params`'s own `units.randomize` on that
one alias, so `random_recovery` differs from `recovery` whenever the trained dictionary
actually helps (failure mode "the control not using the random dictionary").

When `L_mean <= L_base` the site does not matter for one-step prediction (denominator zero or
negative): the corresponding recovery is reported as `None`, with `status: "unavailable"` and a
reason, rather than raising `ZeroDivisionError` or silently dividing (failure mode "division by
zero when the site does not matter").

Implemented by task 4.2.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _mean_loss(real: np.ndarray) -> float:
    return float(np.mean(np.asarray(real, dtype=np.float64)))


def _recovery(*, l_base: float, l_splice: float, l_mean: float) -> dict[str, Any]:
    """`(L_mean - L_splice) / (L_mean - L_base)`, unclipped, or `None` with a reason when the
    denominator is not positive (failure modes "a clipped recovery" and "division by zero when
    the site does not matter")."""
    denominator = l_mean - l_base
    if denominator <= 0.0:
        return {
            "value": None,
            "status": "unavailable",
            "reason": "L_mean <= L_base: the site does not matter for one-step prediction",
        }
    return {"value": (l_mean - l_splice) / denominator, "status": "ok", "reason": None}


def measure(
    base_real: np.ndarray,
    splice_real: np.ndarray,
    mean_ablation_real: np.ndarray,
    random_splice_real: np.ndarray,
) -> dict[str, Any]:
    """The three mean one-step-prediction losses (`L_base`, `L_splice`, `L_mean`) of
    `features/sae_splice`'s own `base`/`splice`/`mean_ablation` aliases, the recovery they
    imply, and the same recovery for the `random_splice` control (design decision 7;
    `specs/sae/spec.md` "Splice recovery instrument")."""
    l_base = _mean_loss(base_real)
    l_splice = _mean_loss(splice_real)
    l_mean = _mean_loss(mean_ablation_real)
    l_random_splice = _mean_loss(random_splice_real)

    recovery = _recovery(l_base=l_base, l_splice=l_splice, l_mean=l_mean)
    random_recovery = _recovery(l_base=l_base, l_splice=l_random_splice, l_mean=l_mean)

    return {
        "L_base": l_base,
        "L_splice": l_splice,
        "L_mean": l_mean,
        "L_random_splice": l_random_splice,
        "recovery": recovery["value"],
        "recovery_status": recovery["status"],
        "recovery_reason": recovery["reason"],
        "random_recovery": random_recovery["value"],
        "random_recovery_status": random_recovery["status"],
        "random_recovery_reason": random_recovery["reason"],
    }
