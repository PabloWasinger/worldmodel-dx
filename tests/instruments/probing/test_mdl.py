"""Known-answer test for `mdl` on the synthetic fixture (design "Contracts":
`instruments/probing/mdl/measure.py`; spec.md "MDL", scenario "Compression beats shuffled
labels"; tasks.md 3.1).

`mdl.measure` is a thin adapter (proposal.md "What Changes": "instruments/probing/mdl/...")
from the `latents` artifact's arrays to `instruments._common.probes.online_code_mdl` (task
2.2, already implemented and its own arithmetic already covered by
`tests/instruments/_common/test_probes.py::test_online_code_mdl_compresses_far_more_for_real_linear_signal`),
so this file does not re-test the online-code arithmetic -- it tests that the adapter is
wired to the right arrays and reproduces the spec's claim on the fixture's own `perfect`
preset: real training labels compress far below the uniform code, a within-training
shuffled-label control does not.

`mdl.measure` still has no callable `measure` (task 1.1's docstring-only skeleton) -- this
file is task 3.1's red phase, made green by task 3.2.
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
from worldmodel_dx.instruments.probing.mdl.measure import measure
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.model import SyntheticModel

_DEVICE = torch.device("cpu")
_MODEL_IDENTITY = {"preset": "perfect", "seed": 0}


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """One-source composition over `dataset` (the pattern `tests/core/test_producers.py`
    and `tests/core/test_composition.py` already use)."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-mdl-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _last_step(array: np.ndarray) -> np.ndarray:
    """`(N, T, D) -> (N, D)`: the last observed step, matching `static_probe`'s own slice
    (`test_static_probe.py::_last_step`) so both instruments score the same features."""
    return array[:, -1, :]


def test_perfect_preset_compresses_far_more_than_its_shuffled_control(
    synthetic_dataset: SyntheticDataset, tmp_path
) -> None:
    """Spec.md "MDL", scenario "Compression beats shuffled labels": compression is
    positive and the shuffled control is at most 0.

    On this exact fixture (`perfect` preset, `synthetic_dataset`'s 64 episodes) the real
    compression comes out around 6.5e4 bits and the shuffled control's compression is
    slightly negative (a permuted-label Ridge fit needs marginally more than the uniform
    code, not less) -- both well clear of the spec's `> 0` / `<= 0` bar.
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
    )

    train = produce_latents(store=store, split="train", limit=2000, **common)
    test = produce_latents(store=store, split="test", limit=2000, **common)

    train_features = _last_step(train.arrays["latents"].astype(np.float32))
    test_features = _last_step(test.arrays["latents"].astype(np.float32))
    train_state = _last_step(train.arrays["targets_state"])
    test_state = _last_step(test.arrays["targets_state"])

    result = measure(train_features, train_state, test_features, test_state, seed=0)

    assert set(result) >= {
        "codelength_bits",
        "uniform_codelength_bits",
        "compression",
        "compression_shuffled_control",
    }
    assert result["compression"] > 0.0
    assert result["compression_shuffled_control"] <= 0.0
    assert result["codelength_bits"] < result["uniform_codelength_bits"]
