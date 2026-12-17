"""Known-answer test for `static_probe` on the synthetic fixture (design "Contracts":
`instruments/probing/static_probe/measure.py`; decisions 2, 3, 6; spec.md "Static probe
with valid dimensions", scenario "Perfect preset and a constant dimension"; tasks.md 3.1).

`static_probe.measure` is a thin adapter (decision 3: "the battery is ported, not
rewritten") from the `latents` artifact's arrays to `instruments._common.probes.
run_probe_battery` (task 2.2, already implemented and its own math already covered by
`tests/instruments/_common/test_probes.py`), so this file does not re-test the battery's
arithmetic -- it tests the one thing only the adapter can get wrong: that it is wired to the
right arrays and reproduces the spec's stated numbers on the fixture's own `perfect` preset
(proposal.md "Why": encoder mixing "none", raw6 == [agent, object, goal] in canvas
coordinates -- the object position is exactly present in the latent, so a linear probe
should recover `state` almost perfectly).

The fixture never has a naturally-constant `state` dimension (`agent_x/y`, `object_x/y` all
move under the "mixed" policy `synthetic_dataset` collects with), so the "one constant
dimension" spec.md's scenario names is planted by hand: an extra target column, appended to
`state`, fixed at the same value on every window -- the same technique
`tests/instruments/_common/test_probes.py::test_constant_target_dim_is_excluded_from_r2_valid_dims`
(design decision 2; `docs/design/2026-09-07-scope.md` Section 6) already uses one level down,
here exercised through the instrument itself rather than `run_probe_battery` directly.

`static_probe.measure` still has no callable `measure` (task 1.1's docstring-only skeleton) --
this file is task 3.1's red phase, made green by task 3.2.

Return shape assumed here (design.md: "`measure(...) -> results per target key` as
`run_probe_battery` returns, plus held-out predictions in `arrays`"): a dict keyed by target
name (`"state"`, `run_probe_battery`'s own per-target block, unchanged) plus a sibling
`"arrays"` key. Task 3.2 is free to adjust this file if a cleaner shape emerges during
implementation -- the numeric claims below are what the spec pins down, not this dict's exact
nesting.
"""

from __future__ import annotations

import numpy as np
import torch

from worldmodel_dx.core.artifacts.latents import produce_latents
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.model.adapters.synthetic import SyntheticModelAdapter
from worldmodel_dx.instruments.probing.static_probe.measure import measure
from worldmodel_dx.instruments.probing.static_probe.report import report
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
_MODEL_IDENTITY = {"preset": "perfect", "seed": 0}
#: A value no window's real `state` ever takes (canvas coordinates live in [-1, 1],
#: `synthetic/config.py`), so appending it as a planted target column is unambiguously
#: the "constant dimension" spec.md's scenario names, never a coincidental real one.
_PLANTED_CONSTANT = 3.0


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (the pattern `tests/core/test_producers.py`
    and `tests/core/test_composition.py` already use)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-static-probe-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _last_step(array: np.ndarray) -> np.ndarray:
    """`(N, T, D) -> (N, D)`: the probe battery scores the final observed step, the same
    slice `state_probe.flatten_time(..., timestep="last")` selects upstream of the battery."""
    return array[:, -1, :]


def _plant_constant_dim(state: np.ndarray) -> np.ndarray:
    """Append one column fixed at `_PLANTED_CONSTANT` on every row: the degenerate
    dimension the spec's scenario names, since the fixture's own `state` dims all vary."""
    constant_column = np.full((len(state), 1), _PLANTED_CONSTANT, dtype=np.float32)
    return np.hstack([state, constant_column])


def _state_block(result: dict) -> dict:
    """`result["state"]` when `measure` keys its return by target name, `result` itself
    otherwise -- see the module docstring's note on the assumed return shape."""
    return result.get("state", result) if isinstance(result, dict) else result


def test_perfect_preset_recovers_state_with_a_planted_degenerate_dimension(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Spec.md "Static probe with valid dimensions", scenario "Perfect preset and a
    constant dimension": the object position dimensions score R² above 0.99, the planted
    constant dimension is listed as degenerate and excluded from `valid_dims`, and
    selectivity exceeds 0.5.

    Numbers below are not arbitrary thresholds: on this exact fixture (`perfect` preset,
    `synthetic_dataset`'s 64 episodes, ridge probe, one planted constant target column)
    linear R² per real dimension comes out above 0.9999 and `selectivity_valid_dims` above
    1.1 -- both cleared with wide margin, so the assertions below (0.99, 0.5) stay robust to
    the exact ridge `alpha`/seed task 3.2 chooses.
    """
    combined, spec = _composition(synthetic_dataset)
    model = SyntheticModelAdapter(
        SyntheticModel.from_preset("perfect", synthetic_dataset.config, seed=0)
    )
    store = ArtifactStore(tmp_path)
    common = dict(
        model=model,
        model_identity=_MODEL_IDENTITY,
        dataset=combined,
        spec=spec,
        seed=0,
        device=_DEVICE,
        targets=("state",),
        pixel_pool=16,
    )

    train = produce_latents(store=store, split="train", limit=2000, **common)
    test = produce_latents(store=store, split="test", limit=2000, **common)

    train_features = _last_step(train.arrays["latents"].astype(np.float32))
    test_features = _last_step(test.arrays["latents"].astype(np.float32))
    train_state = _plant_constant_dim(_last_step(train.arrays["targets_state"]))
    test_state = _plant_constant_dim(_last_step(test.arrays["targets_state"]))
    test_window_episodes = test.arrays["window_episodes"]

    result = measure(
        train_features,
        train_state,
        test_features,
        test_state,
        test_window_episodes,
        train_pixels_pooled=train.arrays["pixels_pooled"],
        test_pixels_pooled=test.arrays["pixels_pooled"],
        alpha=1.0,
        scale_targets=False,
        mlp_hidden=[32],
        mlp_max_iter=200,
        seed=0,
        n_bootstrap_resamples=20,
        angle_dims=None,
    )
    block = _state_block(result)

    real_dims = [0, 1, 2, 3]  # agent_x, agent_y, object_x, object_y
    planted_dim = 4

    assert planted_dim in block["degenerate_dims"]
    assert planted_dim not in block["valid_dims"]
    assert sorted(block["valid_dims"]) == real_dims

    linear = block["linear"]
    for dim in real_dims:
        assert linear["r2_per_dim"][dim] > 0.99, (
            f"real state dimension {dim} scored R²={linear['r2_per_dim'][dim]!r}, "
            "expected above 0.99 (proposal.md 'Why': the object/agent position is exactly "
            "present in the 'perfect' preset's latent)"
        )
    assert linear["r2_valid_dims"] > 0.99

    selectivity = linear.get("selectivity_valid_dims", linear.get("selectivity"))
    assert selectivity is not None and selectivity > 0.5


def test_report_prints_the_r2_confidence_interval() -> None:
    """Round-2 review finding: `report.py`'s module docstring claims the canonical report
    includes "the R² interval resampled by episode (design decision 7)", so `report()` must
    actually read and print `block["linear"]["r2_ci"]` -- the field `run_probe_battery`
    populates via `clustered_bootstrap_ci` (`_common/probes.py`) -- not merely claim to.

    A hand-built `metrics` dict is enough here: this is a formatting unit test for `report`,
    a pure function, independent of `measure`'s own fixture-driven numbers (already covered
    above)."""
    metrics = {
        "state": {
            "valid_dims": [0],
            "linear": {
                "r2_per_dim": [0.9],
                "r2_valid_dims": 0.9,
                "r2_ci": [0.85, 0.95],
                "selectivity_valid_dims": 0.6,
            },
            "mlp": {"r2_valid_dims": 0.91},
            "baselines": {
                "random_encoder": {"r2_valid_dims_mean": 0.1},
                "raw_pixels": {"r2_valid_dims": 0.4},
            },
            "gate": {"verdict": "pass"},
        }
    }

    text = report(metrics)

    assert "state\tlinear_r2_ci_low\t0.850000" in text
    assert "state\tlinear_r2_ci_high\t0.950000" in text
