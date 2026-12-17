"""`measure(train_act, test_act, lens_jacobian, lens_source_mean, lens_target_mean, *,
n_atoms=25, seed=0, random_control=False) -> {site: {...}, ...}`.

The clip vocabulary is built once, from `train_act[target]`'s activation at the lens position
(`instruments._common.probes.last_observed_step`, the same position `probing/jacobian_lens`
reads), centered on the lens artifact's own `target_mean` and normalized
(`core.model.jspace.clip_vocabulary`) -- never refit per source, since it is a property of the
lens target alone (design decision 2: "the position the lens averaged over"). Its post-drop
size and drop count (`vocabulary_size`, `dropped`) are computed from this real vocabulary
*whether or not* `random_control` is set, so `controls.random_vocabulary`'s matched control
(spec.md "Random vocabulary control") reports the identical `vocabulary_size` and `n_atoms` by
construction -- only the atoms themselves are replaced by `core.model.jspace.
random_vocabulary` of that same size, per `controls.py`'s own module docstring.

For each lens source site, the vocabulary is pulled back through that source's own Jacobian
(`core.model.jspace.pullback`) and the test activation, centered on the lens artifact's own
`source_mean` for that site (never the source's own recomputed train mean -- design decision 4:
"the offset is the lens `source_mean`", the exact centering `scale_units` uses at intervention
time), is decomposed by `core.model.jspace.nonneg_matching_pursuit`. A disconnected source's
zero Jacobian pulls back to zero atoms, so its decomposition is always empty and its explained
fraction is exactly 0 (spec.md "Disconnected source reads zero").

The explained fraction reported at each atom budget is the *aggregate* energy ratio over every
test window, `1 - (sum of every window's residual energy) / (sum of every window's activation
energy)` (spec.md "J-space instrument": literal `Σ‖r‖² / Σ‖x‖²`) -- not `core.model.jspace.
explained_fraction`'s own per-window value, which is batched over the leading dimension for a
different caller (`scale_units`/the `jspace` units kind, which need one score per row, never a
single pooled score across a whole test set).

`reference_self` (spec.md "Self-dictionary reference") decomposes the *same* centered test
activation against a second vocabulary built from the source's own train activations, with no
pullback at all -- always computed, regardless of `random_control`, since it is a reference,
never a control (task 3.1's own failure mode: "a self-dictionary reference reported as a
control").

`examples` picks up to 32 test windows with `seed` (`numpy.random.default_rng`, matching every
other instrument's own convention for a reproducible sample) and reports each one's five
largest atoms as vocabulary window indices -- the real vocabulary's own `kept_index` under the
clip vocabulary, or the atom's own position in the random vocabulary under
`random_control` (there is no real window behind a random atom).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from worldmodel_dx.core.model.jspace import (
    clip_vocabulary,
    nonneg_matching_pursuit,
    pullback,
    random_vocabulary,
)
from worldmodel_dx.instruments._common.lenses import split_sources_and_target
from worldmodel_dx.instruments._common.probes import last_observed_step

#: Atom-count budgets the explained-fraction curve always reports, beside `n_atoms` itself
#: (spec.md "J-space instrument": "at `n_atoms` and at 1, 5 and 10 atoms"). A budget above
#: `n_atoms` is clipped to `n_atoms`, so a run with `n_atoms < 10` never asks the solver for
#: more atoms than it was configured with.
_EXPLAINED_BUDGETS: tuple[int, ...] = (1, 5, 10)

#: Up to this many test windows are reported as examples (spec.md "J-space instrument": "up to
#: 32 test windows").
_MAX_EXAMPLES = 32

#: Each reported example shows its five largest atoms (spec.md "J-space instrument": "their
#: five largest atoms").
_EXAMPLE_TOP_ATOMS = 5

#: The fraction of atoms whose combined coefficient mass is reported by `top1pct_mass` (spec.md
#: "J-space instrument": "the 1% most used atoms").
_TOP_MASS_FRACTION = 0.01


def _select_device() -> torch.device:
    """MPS on a Mac when available, else CUDA, else CPU -- mirrors `core/runner/resolve.py::
    _select_device` (private there; re-declared here since `core` never imports from
    `instruments`, module docstring)."""
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _to_tensor(array: np.ndarray, *, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array, dtype=np.float32), device=device)


def _aggregate_explained(x: torch.Tensor, residual: torch.Tensor) -> float:
    """`1 - Σ‖r‖² / Σ‖x‖²`, pooled over every row of `x` (module docstring), `0` when the
    pooled activation energy is 0."""
    x_energy = float((x**2).sum().item())
    if x_energy <= 0.0:
        return 0.0
    residual_energy = float((residual**2).sum().item())
    return 1.0 - residual_energy / x_energy


def _top1pct_mass(coef: torch.Tensor) -> float:
    if coef.numel() == 0 or coef.shape[1] == 0:
        return 0.0
    mass_per_atom = coef.sum(dim=0)
    total_mass = float(mass_per_atom.sum().item())
    if total_mass <= 0.0:
        return 0.0
    k = max(1, int(np.ceil(_TOP_MASS_FRACTION * mass_per_atom.shape[0])))
    top_mass = float(torch.topk(mass_per_atom, k).values.sum().item())
    return top_mass / total_mass


def _examples(
    coef: torch.Tensor, atom_window_index: torch.Tensor, *, seed: int
) -> list[dict[str, Any]]:
    n_windows = coef.shape[0]
    if n_windows == 0:
        return []
    n_examples = min(_MAX_EXAMPLES, n_windows)
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(n_windows, size=n_examples, replace=False))
    examples: list[dict[str, Any]] = []
    for row in chosen:
        row_coef = coef[int(row)]
        support = int((row_coef > 0).sum().item())
        top_k = min(_EXAMPLE_TOP_ATOMS, support)
        atoms: list[int] = []
        coefficients: list[float] = []
        if top_k > 0:
            top = torch.topk(row_coef, top_k)
            atoms = [int(atom_window_index[int(i)].item()) for i in top.indices.tolist()]
            coefficients = [float(v) for v in top.values.tolist()]
        examples.append({"test_window": int(row), "atoms": atoms, "coefficients": coefficients})
    return examples


def _explained_curve(x: torch.Tensor, atoms: torch.Tensor, *, n_atoms: int) -> dict[str, float]:
    curve: dict[str, float] = {}
    for label, budget in [(str(b), b) for b in _EXPLAINED_BUDGETS] + [("n_atoms", n_atoms)]:
        clipped = max(1, min(budget, n_atoms))
        _, residual = nonneg_matching_pursuit(x, atoms, clipped)
        curve[label] = _aggregate_explained(x, residual)
    return curve


def measure(
    train_act: Mapping[str, np.ndarray],
    test_act: Mapping[str, np.ndarray],
    lens_jacobian: Mapping[str, np.ndarray],
    lens_source_mean: Mapping[str, np.ndarray],
    lens_target_mean: np.ndarray,
    *,
    n_atoms: int = 25,
    seed: int = 0,
    random_control: bool = False,
) -> dict[str, Any]:
    if not train_act or not test_act:
        raise ValueError("probing/jspace needs a source and a target site")
    if list(train_act) != list(test_act):
        raise ValueError(
            f"train and test activations name different sites: {list(train_act)!r} != "
            f"{list(test_act)!r}"
        )
    if n_atoms < 1:
        raise ValueError(f"n_atoms must be at least 1, got {n_atoms!r}")
    sources, target = split_sources_and_target(list(train_act))

    device = _select_device()
    target_mean = _to_tensor(lens_target_mean, device=device)
    target_train = _to_tensor(last_observed_step(np.asarray(train_act[target])), device=device)

    # The real clip vocabulary is always built, so `vocabulary_size`/`dropped` match between
    # the primary reading and its random-vocabulary control by construction (module
    # docstring).
    real_vocabulary, kept_index, n_dropped = clip_vocabulary(target_train, target_mean)
    vocabulary_size = int(real_vocabulary.shape[0])

    if random_control:
        d_target = int(target_mean.shape[-1])
        vocabulary = random_vocabulary(vocabulary_size, d_target, seed).to(device)
        atom_window_index = torch.arange(vocabulary_size, device=device)
    else:
        vocabulary = real_vocabulary
        atom_window_index = kept_index

    results: dict[str, Any] = {}
    for name in sources:
        jacobian = _to_tensor(lens_jacobian[name], device=device)
        source_mean = _to_tensor(lens_source_mean[name], device=device)

        atoms, _norms = pullback(vocabulary, jacobian)

        test_source = _to_tensor(last_observed_step(np.asarray(test_act[name])), device=device)
        x = test_source - source_mean

        explained = _explained_curve(x, atoms, n_atoms=n_atoms)
        coef, _residual = nonneg_matching_pursuit(x, atoms, n_atoms)
        support_mean = (
            float((coef > 0).sum(dim=-1).to(torch.float32).mean().item()) if coef.shape[0] else 0.0
        )
        top1pct_mass = _top1pct_mass(coef)
        examples = _examples(coef, atom_window_index, seed=seed)

        source_train = _to_tensor(last_observed_step(np.asarray(train_act[name])), device=device)
        self_atoms, _self_kept, _self_dropped = clip_vocabulary(source_train, source_mean)
        _, self_residual = nonneg_matching_pursuit(x, self_atoms, n_atoms)
        reference_self = _aggregate_explained(x, self_residual)

        results[name] = {
            "explained": explained,
            "support_mean": support_mean,
            "top1pct_mass": top1pct_mass,
            "examples": examples,
            "vocabulary_size": vocabulary_size,
            "dropped": n_dropped,
            "reference_self": reference_self,
        }

    return results
