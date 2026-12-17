"""Reference test for the data contract.

Loads the five stored manifests of `WMDX_LEGACY_OUTPUTS/data` (the origin's real PushT
collections: `pusht_weak`, `pusht_cog_weak`, `pusht_color_weak`, `pusht_damp_weak`,
`pusht_square_weak`, each `10k_64_swm__PushT-v1`) and checks three things the ported
`core.data.manifest` module must reproduce bit-exact (ADR-0020: deterministic quantities
reproduce bit-exact, a mismatch stops the change and reaches the owner, never a code change to
match):

1. `assign_episode_splits` partitions every one of the 10000 episodes of each dataset, and the
   recomputed split sizes equal the sizes the origin recorded in each manifest's own
   `split_sizes` field at write time -- a real cross-check of the ported hash-and-bucket math,
   not a tautology, since `load_manifest` ignores that field and `split_assignment()` re-derives
   it purely from `dataset_uid` + `split_salt` + `split_ratios` (manifest.py's own docstring).
2. For `pusht_weak_10k_64_swm__PushT-v1` specifically: the derived test split has exactly 985
   episodes, the number recorded independently in the source run's `eval/v1/metrics.json`; and
   `compute_content_hash` of the 3.4 GB
   dataset equals the manifest's stored `content_hash`. Design "Risks": "[Content hash of a
   3.4 GB dataset takes minutes] -> slow, one dataset, owner's machine" -- only this one dataset
   is hashed, not all five.
3. `adapters.synthetic.SyntheticSource` presents the same window interface (keys, tensor rank,
   the `num_steps=4` history axis, dtype) a real swm dataset gives `composition.py`/`windows.py`,
   opening `pusht_weak_10k_64_swm__PushT-v1` through `stable_worldmodel`'s own `load_dataset` and
   comparing its first window to a `SyntheticSource` window built from the synthetic fixture.
   Design "Risks": "[SyntheticSource drifts from swm's window shapes] -> one test compares its
   window keys and shapes with the Lance dataset on the owner's machine (slow)." `pixels` and
   `action` are asserted shape-equal (both a 64x64x3 canvas, both a 2D action, at this fixed
   `num_steps`/`frameskip`); `state` is asserted rank- and history-equal only, since its width is
   environment-specific (swm's PushT state carries agent + block pose, 7 floats; the synthetic
   fixture's state is 4) -- decision 3's seam is the shared window *interface*, not identical
   per-column dimensionality across two different environments.

`slow` and skipped outright (`pytest.skip` in the module-scoped `legacy_data_dir` fixture below,
not just the marker) when `WMDX_LEGACY_OUTPUTS` is unset, the convention `tests/core/
test_runs.py`, `test_pusht_reference.py` and `test_lewm_reference.py` already use, so CI --
which never sets it -- never touches the stored outputs tree. Task 5.2 records the measured
numbers (and the content-hash timing) in `progress.md`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.manifest import (
    MANIFEST_SUFFIX,
    MANIFEST_VERSION,
    compute_content_hash,
    find_manifest,
)
from worldmodel_dx.synthetic.data import SyntheticDataset

# The five stored datasets under `WMDX_LEGACY_OUTPUTS/data` (design "Risks", spec.md "Stored
# manifests reproduced"). Discovered by globbing rather than hardcoding the names, but the count
# is pinned: a sixth dataset appearing (or one going missing) is itself worth escalating, not
# silently absorbing.
_EXPECTED_DATASET_COUNT = 5
_N_EPISODES = 10000

# The dataset content-hashed and window-compared below (design "Risks": "one dataset").
_REFERENCE_DATASET_ID = "pusht_weak_10k_64_swm__PushT-v1"
_REFERENCE_TEST_EPISODES = 985
_REFERENCE_DATASET_UID = "1360675bd1d24af28e71e24b0fccbbe9"

# Independent provenance for `_REFERENCE_TEST_EPISODES` (project rules: "a number you cite comes
# from the run index, with its run id"): the source run's own eval metrics, computed by the
# origin codebase from the same dataset, not by anything ported here.
_REFERENCE_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_REFERENCE_METRICS_RELPATH = Path("eval") / "v1" / "metrics.json"

# The fixed window shape `SyntheticSource` presents (its own module docstring: "no num_steps/
# frameskip"), matching `CompositionSpec`'s defaults.
_NUM_STEPS = 4
_FRAMESKIP = 1
_WINDOW_KEYS = ("pixels", "action", "state")


@pytest.fixture(scope="module")
def legacy_data_dir() -> Path:
    """The `data/` directory of `WMDX_LEGACY_OUTPUTS`; skips every test in this module (not
    just the marker) when the variable is unset, so CI never touches the stored outputs tree."""
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(legacy_outputs) / "data"


@pytest.mark.slow
def test_five_manifests_load_and_every_split_partitions_10000_episodes(
    legacy_data_dir: Path,
) -> None:
    """spec.md "Stored manifests reproduced": the five stored manifests load, each dataset has
    10000 episodes, `assign_episode_splits` partitions every one of them (no gap, no overlap),
    and the recomputed split sizes reproduce what the origin recorded in each manifest's own
    `split_sizes` field at write time."""
    dataset_paths = sorted(legacy_data_dir.glob("*.lance"))
    assert len(dataset_paths) == _EXPECTED_DATASET_COUNT, (
        f"expected {_EXPECTED_DATASET_COUNT} datasets under {legacy_data_dir}, "
        f"found {[p.name for p in dataset_paths]}"
    )

    for dataset_path in dataset_paths:
        manifest = find_manifest(dataset_path)
        assert manifest is not None, f"no manifest beside {dataset_path}"
        assert manifest.n_episodes == _N_EPISODES, (
            f"{dataset_path.name}: expected {_N_EPISODES} episodes, got {manifest.n_episodes}"
        )

        split_assignment = manifest.split_assignment()
        combined = sorted(
            split_assignment["train"] + split_assignment["val"] + split_assignment["test"]
        )
        assert combined == list(range(_N_EPISODES)), (
            f"{dataset_path.name}: derived splits do not partition all {_N_EPISODES} episodes"
        )

        recomputed_sizes = {name: len(eps) for name, eps in split_assignment.items()}
        manifest_json_path = Path(f"{dataset_path}{MANIFEST_SUFFIX}")
        stored_sizes = json.loads(manifest_json_path.read_text())["split_sizes"]
        assert recomputed_sizes == stored_sizes, (
            f"{dataset_path.name}: recomputed split sizes {recomputed_sizes} do not reproduce "
            f"the sizes recorded at write time {stored_sizes}"
        )


@pytest.mark.slow
def test_pusht_weak_reference_test_count_and_content_hash(legacy_data_dir: Path) -> None:
    """spec.md "Reference dataset": the manifest of `pusht_weak_10k_64_swm__PushT-v1` loads its
    stored `dataset_uid` and `content_hash`, the derived test split has 985 episodes out of
    10000 -- the count `eval/v1/metrics.json` of run `tp_pusht_4090_converge_20260616-221527`
    recorded independently -- and the recomputed content hash equals the stored one."""
    dataset_path = legacy_data_dir / f"{_REFERENCE_DATASET_ID}.lance"
    manifest = find_manifest(dataset_path)
    assert manifest is not None, f"no manifest beside {dataset_path}"
    assert manifest.dataset_id == _REFERENCE_DATASET_ID
    assert manifest.dataset_uid == _REFERENCE_DATASET_UID
    assert manifest.n_episodes == _N_EPISODES

    test_episodes = manifest.episodes("test")
    assert len(test_episodes) == _REFERENCE_TEST_EPISODES

    metrics_path = legacy_data_dir.parent / "train" / _REFERENCE_RUN_ID / _REFERENCE_METRICS_RELPATH
    metrics = json.loads(metrics_path.read_text())
    assert metrics["dataset_id"] == _REFERENCE_DATASET_ID
    assert metrics["split"]["n_test_episodes"] == _REFERENCE_TEST_EPISODES, (
        f"recomputed test-episode count does not reproduce the one recorded in {metrics_path}"
    )

    recomputed_hash = compute_content_hash(dataset_path)
    assert recomputed_hash == manifest.content_hash
    assert recomputed_hash == metrics["dataset_content_hash"]


@pytest.mark.slow
def test_synthetic_source_window_matches_swm_reference_dataset_window(
    legacy_data_dir: Path, synthetic_dataset: SyntheticDataset
) -> None:
    """design "Risks": `SyntheticSource`'s window (keys, tensor rank, `num_steps` history axis,
    dtype) matches what `stable_worldmodel`'s own reader gives `pusht_weak_10k_64_swm__PushT-v1`
    at the same window shape -- the seam `load_composition` relies on to treat both the same
    way (decision 3)."""
    from stable_worldmodel.data.utils import load_dataset

    dataset_path = legacy_data_dir / f"{_REFERENCE_DATASET_ID}.lance"
    swm_dataset = load_dataset(
        str(dataset_path),
        format="lance",
        num_steps=_NUM_STEPS,
        frameskip=_FRAMESKIP,
        keys_to_load=list(_WINDOW_KEYS),
    )
    swm_window = swm_dataset[0]

    source = SyntheticSource(
        synthetic_dataset, dataset_uid="test-data-reference-uid", name="synthetic-reference"
    )
    synthetic_window = source[0]

    assert set(swm_window) == set(synthetic_window) == set(_WINDOW_KEYS)

    for key in _WINDOW_KEYS:
        swm_value, synthetic_value = swm_window[key], synthetic_window[key]
        assert torch.is_tensor(swm_value) and torch.is_tensor(synthetic_value), key
        assert swm_value.dtype == synthetic_value.dtype, key
        assert swm_value.shape[0] == synthetic_value.shape[0] == _NUM_STEPS, key

    # Both a 64x64 RGB canvas at num_steps=4, and both a 2D (history, action_dim) action with
    # the frameskip axis already squeezed out (SyntheticSource's own docstring) -- fully
    # shape-equal across the two environments.
    assert (
        swm_window["pixels"].shape
        == synthetic_window["pixels"].shape
        == (
            _NUM_STEPS,
            3,
            64,
            64,
        )
    )
    assert swm_window["action"].shape == synthetic_window["action"].shape == (_NUM_STEPS, 2)

    # `state` is environment-specific in width (swm's PushT state is 7 floats -- agent position,
    # velocity, block pose; the synthetic fixture's is 4); only the shared interface -- a 2D
    # (history, state_dim) tensor with the same history axis -- is part of the seam.
    assert swm_window["state"].ndim == synthetic_window["state"].ndim == 2


def test_synthetic_source_manifest_uses_current_version(
    synthetic_dataset: SyntheticDataset,
) -> None:
    source = SyntheticSource(
        synthetic_dataset, dataset_uid="test-data-reference-uid", name="synthetic-reference"
    )

    assert source.manifest().version == MANIFEST_VERSION == 3
