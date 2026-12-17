"""Known-answer tests for the `jlens` steering source.

Task 5.1's own red phase: `core/model/interventions.py` does not resolve a `jlens` source until
this task lands, so every test below fails (`ValueError: a source must have exactly one of
...`) until it is implemented.

Every test builds real `jacobian_lens`/`head` artifacts on `synthetic:linear` (through
`produce_jacobian_lens`/`produce_head`, never hand-constructed fakes: unlike
`tests/core/test_interventions.py::_put_linear_head`, the "Better than the probe" scenario
needs a genuine fitted probe, not one this test's own author could tune to pass) and calls
`model.encode` directly under `apply_interventions` (a producer call, design.md decision 1's
own "one differentiation primitive" module's sibling entry point) -- the same style
`tests/core/test_interventions.py`'s own op-level tests use, not the full `run_resolved`
pipeline (that is `tests/core/test_runner_preflight.py`'s own job for the static checks).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts.activations import produce_activations
from worldmodel_dx.core.artifacts.heads import produce_head
from worldmodel_dx.core.artifacts.jacobian_lens import produce_jacobian_lens
from worldmodel_dx.core.artifacts.store import Artifact, ArtifactStore
from worldmodel_dx.core.artifacts.windows import select_windows
from worldmodel_dx.core.data.adapters.synthetic import SyntheticSource
from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    LoadedSource,
    SourceSpec,
    parse_selection,
)
from worldmodel_dx.core.data.manifest import DatasetManifest
from worldmodel_dx.core.model.interventions import apply_interventions, resolve_interventions
from worldmodel_dx.core.model.sites import capture_sites
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.synthetic.config import SyntheticConfig
from worldmodel_dx.synthetic.data import SyntheticDataset
from worldmodel_dx.synthetic.linear import USED_DIM

_DEVICE = torch.device("cpu")
_SEED = 0
_TRAIN_LIMIT = 300
_TEST_LIMIT = 60

_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"
_PROJECTOR = "projector.out"

#: A state dimension inside `u_used` (design.md decision 7: "a dimension inside `u_used` lives
#: in both halves" of block 0's own CLS) -- the "Better than the probe" scenario's own
#: dimension.
_USED_STATE_DIM = 0
assert _USED_STATE_DIM < USED_DIM


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-jlens-steering-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


def _one_frame_pixels(batch: int) -> torch.Tensor:
    config = SyntheticConfig()
    return torch.randint(
        0, 256, (batch, 1, 3, config.canvas_size, config.canvas_size), dtype=torch.uint8
    )


def _head_predict(head: Artifact, x: torch.Tensor) -> torch.Tensor:
    """The head's own prediction path (`tests/instruments/test_interventions_e2e.py::
    _head_predict`'s own sibling): standardize with the fit-split statistics, then apply the
    trained `nn.Linear`'s raw `weight`/`bias` -- independent of `core/model/interventions.py::
    _linear_head_weight_bias`'s own fold, which this file's own tests exercise through
    `resolve_interventions`."""
    vector = np.asarray(head.arrays["param.vector"], dtype=np.float32)
    out = int(head.arrays["test_pred"].shape[-1])
    f_dim = (vector.shape[0] - out) // out
    weight = torch.as_tensor(vector[: out * f_dim].reshape(out, f_dim))
    bias = torch.as_tensor(vector[out * f_dim :])
    standardization = head.meta["standardization"]
    mean = torch.as_tensor(np.asarray(standardization["mean"], dtype=np.float32))
    std = torch.as_tensor(np.asarray(standardization["std"], dtype=np.float32))
    z = (x - mean) / std
    return z @ weight.T + bias


class _Fixture:
    """One `synthetic:linear` train/test window selection and store, shared by every artifact
    this file's own tests build -- `tests/instruments/test_lenses_e2e.py::_Fixture`'s own
    sibling, scoped to this file's own steering scenarios."""

    def __init__(self, dataset: SyntheticDataset, tmp_path) -> None:
        self.combined, self.spec = _composition(dataset)
        self.model, self.identity, _scaler = resolve_model(
            "synthetic:linear", outputs_root=tmp_path
        )
        self.store = ArtifactStore(tmp_path / "store")
        self.train_windows = select_windows(
            self.combined, "train", limit=_TRAIN_LIMIT, rng=np.random.default_rng(_SEED)
        )
        self.test_windows = select_windows(
            self.combined, "test", limit=_TEST_LIMIT, rng=np.random.default_rng(_SEED)
        )

    def lens(self, sources: list[str], target: str) -> Artifact:
        return produce_jacobian_lens(
            store=self.store,
            model=self.model,
            model_identity=self.identity,
            dataset=self.combined,
            spec=self.spec,
            split="train",
            limit=None,
            seed=_SEED,
            device=_DEVICE,
            sources=sources,
            target=target,
            selected_windows=self.train_windows,
        )

    def head(self, site: str) -> Artifact:
        return produce_head(
            store=self.store,
            model=self.model,
            model_identity=self.identity,
            dataset=self.combined,
            spec=self.spec,
            limit=None,
            seed=_SEED,
            device=_DEVICE,
            site=site,
            benchmark="column:state",
            kind="linear",
            tokens="cls",
            selected_train_windows=self.train_windows,
            selected_test_windows=self.test_windows,
        )


@pytest.fixture
def linear_fixture(synthetic_dataset: SyntheticDataset, tmp_path) -> _Fixture:
    return _Fixture(synthetic_dataset, tmp_path)


# == spec.md "The pulled-back row moves the downstream readout" ================================


def test_jlens_add_moves_the_downstream_readout_by_alpha_times_squared_norm(
    linear_fixture: _Fixture,
) -> None:
    """`add` with a one-row `jlens` source and `alpha` at `encoder.blocks.1.resid_post` changes
    the head on `projector.out`'s own prediction by `alpha` times the squared norm of `Jᵀ w`
    within 1e-4 -- `J` and the head's own folded row `w` computed independently here from the
    lens/head artifacts' own arrays, not read back from `resolve_interventions`'s own resolved
    tensor (which would make this a tautological check of the code against itself)."""
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR)
    output = 0
    alpha = 0.6

    jacobian = torch.as_tensor(np.asarray(lens.arrays[f"jacobian.{_BLOCK1}"], dtype=np.float32))
    vector = np.asarray(head.arrays["param.vector"], dtype=np.float32)
    out = int(head.arrays["test_pred"].shape[-1])
    f_dim = (vector.shape[0] - out) // out
    raw_weight = torch.as_tensor(vector[: out * f_dim].reshape(out, f_dim))
    std = torch.as_tensor(np.asarray(head.meta["standardization"]["std"], dtype=np.float32))
    folded_weight = raw_weight / std
    w = folded_weight[output]
    v_expected = w @ jacobian  # (d_source,) == J^T w
    expected_delta = alpha * (v_expected @ v_expected)

    pixels = _one_frame_pixels(4)
    with capture_sites(linear_fixture.model, [_PROJECTOR]) as acts:
        linear_fixture.model.encode(pixels)
    baseline = acts[_PROJECTOR].squeeze(1).clone()

    specs = [
        {
            "site": _BLOCK1,
            "op": "add",
            "where": "cls",
            "source": {"jlens": {"artifact": lens.hash, "head": head.hash, "outputs": [output]}},
            "params": {"alpha": alpha},
        }
    ]
    resolved = resolve_interventions(specs, model=linear_fixture.model, store=linear_fixture.store)
    with apply_interventions(linear_fixture.model, resolved):
        with capture_sites(linear_fixture.model, [_PROJECTOR]) as acts:
            linear_fixture.model.encode(pixels)
    steered = acts[_PROJECTOR].squeeze(1)

    baseline_pred = _head_predict(head, baseline)[:, output]
    steered_pred = _head_predict(head, steered)[:, output]
    actual_delta = steered_pred - baseline_pred

    assert torch.allclose(actual_delta, expected_delta.expand_as(actual_delta), atol=1e-4), (
        f"expected delta {expected_delta.item()}, got {actual_delta}"
    )


# == spec.md "Better than the probe at equal norm" ==============================================


def test_jlens_edit_moves_the_downstream_readout_more_than_an_equal_norm_probe_edit(
    linear_fixture: _Fixture,
) -> None:
    """A `jlens` edit and a `head` edit (a linear head trained at `encoder.blocks.0.resid_post`
    for `state[_USED_STATE_DIM]`) of equal norm, both applied at `encoder.blocks.0.resid_post`
    (which carries `state[_USED_STATE_DIM]` in components -- `R @ u`'s own half of block 0's CLS
    -- `encoder.blocks.1.resid_post` never reads, design.md decision 7): the downstream readout
    (a linear head trained at `encoder.blocks.1.resid_post`) moves strictly more under the
    `jlens` edit."""
    lens = linear_fixture.lens([_BLOCK0], _BLOCK1)
    probe_head = linear_fixture.head(_BLOCK0)
    target_head = linear_fixture.head(_BLOCK1)
    dim = _USED_STATE_DIM

    jlens_specs = [
        {
            "site": _BLOCK0,
            "op": "add",
            "where": "cls",
            "source": {
                "jlens": {"artifact": lens.hash, "head": target_head.hash, "outputs": [dim]}
            },
        }
    ]
    jlens_resolved = resolve_interventions(
        jlens_specs, model=linear_fixture.model, store=linear_fixture.store
    )
    v_jlens = jlens_resolved[0].tensors["v"]

    probe_specs = [
        {
            "site": _BLOCK0,
            "op": "add",
            "where": "cls",
            "source": {"head": {"artifact": probe_head.hash, "outputs": [dim]}},
        }
    ]
    probe_resolved = resolve_interventions(
        probe_specs, model=linear_fixture.model, store=linear_fixture.store
    )
    v_probe = probe_resolved[0].tensors["v"]

    # Equal edit norm (spec.md "of equal norm"): scale the probe's own alpha so
    # `alpha_probe * v_probe` has the same norm as the jlens row (`alpha_jlens = 1.0`).
    alpha_probe = float(v_jlens.norm() / v_probe.norm())

    pixels = _one_frame_pixels(4)
    with capture_sites(linear_fixture.model, [_BLOCK1]) as acts:
        linear_fixture.model.encode(pixels)
    baseline = acts[_BLOCK1][:, 0, :].clone()
    baseline_pred = _head_predict(target_head, baseline)[:, dim]

    with apply_interventions(linear_fixture.model, jlens_resolved):
        with capture_sites(linear_fixture.model, [_BLOCK1]) as acts:
            linear_fixture.model.encode(pixels)
    jlens_steered = acts[_BLOCK1][:, 0, :]
    jlens_pred = _head_predict(target_head, jlens_steered)[:, dim]
    jlens_shift = (jlens_pred - baseline_pred).abs()

    probe_specs[0]["params"] = {"alpha": alpha_probe}
    probe_resolved = resolve_interventions(
        probe_specs, model=linear_fixture.model, store=linear_fixture.store
    )
    with apply_interventions(linear_fixture.model, probe_resolved):
        with capture_sites(linear_fixture.model, [_BLOCK1]) as acts:
            linear_fixture.model.encode(pixels)
    probe_steered = acts[_BLOCK1][:, 0, :]
    probe_pred = _head_predict(target_head, probe_steered)[:, dim]
    probe_shift = (probe_pred - baseline_pred).abs()

    assert torch.all(jlens_shift > probe_shift), (
        f"jlens shift {jlens_shift} must exceed the equal-norm probe shift {probe_shift}"
    )


# == spec.md "Random control" ====================================================================


def test_random_edits_of_equal_norm_move_the_readout_far_less_than_jlens(
    linear_fixture: _Fixture,
) -> None:
    """16 seeded `random` edits of the same norm as a `jlens` edit, applied at
    `encoder.blocks.1.resid_post`: the mean absolute shift of the head on `projector.out` is at
    most a quarter of the `jlens` shift."""
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR)
    output = 0

    jlens_specs = [
        {
            "site": _BLOCK1,
            "op": "add",
            "where": "cls",
            "source": {"jlens": {"artifact": lens.hash, "head": head.hash, "outputs": [output]}},
        }
    ]
    jlens_resolved = resolve_interventions(
        jlens_specs, model=linear_fixture.model, store=linear_fixture.store
    )
    v_jlens = jlens_resolved[0].tensors["v"]
    f_dim = v_jlens.shape[0]
    edit_norm = float(v_jlens.norm())

    pixels = _one_frame_pixels(4)
    with capture_sites(linear_fixture.model, [_PROJECTOR]) as acts:
        linear_fixture.model.encode(pixels)
    baseline = acts[_PROJECTOR].squeeze(1).clone()
    baseline_pred = _head_predict(head, baseline)[:, output]

    with apply_interventions(linear_fixture.model, jlens_resolved):
        with capture_sites(linear_fixture.model, [_PROJECTOR]) as acts:
            linear_fixture.model.encode(pixels)
    jlens_steered = acts[_PROJECTOR].squeeze(1)
    jlens_shift = (_head_predict(head, jlens_steered)[:, output] - baseline_pred).abs().mean()

    random_shifts = []
    for seed in range(16):
        random_specs = [
            {
                "site": _BLOCK1,
                "op": "add",
                "where": "cls",
                "source": {"random": {"seed": seed, "k": 1}},
                "params": {"alpha": edit_norm, "f_dim": f_dim},
            }
        ]
        random_resolved = resolve_interventions(random_specs, model=linear_fixture.model)
        with apply_interventions(linear_fixture.model, random_resolved):
            with capture_sites(linear_fixture.model, [_PROJECTOR]) as acts:
                linear_fixture.model.encode(pixels)
        random_steered = acts[_PROJECTOR].squeeze(1)
        random_shifts.append(
            (_head_predict(head, random_steered)[:, output] - baseline_pred).abs().mean()
        )

    mean_random_shift = torch.stack(random_shifts).mean()
    assert mean_random_shift <= 0.25 * jlens_shift, (
        f"mean random shift {mean_random_shift.item()} exceeds a quarter of the jlens shift "
        f"{jlens_shift.item()}"
    )


# == spec.md "Identity of the source" ============================================================


def test_producer_identity_records_the_lens_and_head_ids_and_the_edit_tensors_hash(
    linear_fixture: _Fixture,
) -> None:
    """A producer (`produce_activations`) run with a `jlens` intervention records, in its own
    identity, the lens artifact id, the head artifact id, the outputs and the edit tensor's
    hash (`core/model/interventions.py`'s own module docstring: producers add `[r.identity for
    r in resolved]` to their identity inputs)."""
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR)

    artifact = produce_activations(
        store=linear_fixture.store,
        model=linear_fixture.model,
        model_identity=linear_fixture.identity,
        dataset=linear_fixture.combined,
        spec=linear_fixture.spec,
        split="train",
        limit=4,
        seed=_SEED,
        device=_DEVICE,
        sites=[_PROJECTOR],
        tokens="cls",
        interventions=[
            {
                "site": _BLOCK1,
                "op": "add",
                "where": "cls",
                "source": {"jlens": {"artifact": lens.hash, "head": head.hash, "outputs": [0]}},
                "params": {"alpha": 0.5},
            }
        ],
    )

    recorded = artifact.meta["inputs"]["interventions"][0]
    assert recorded["source"]["kind"] == "jlens"
    assert recorded["source"]["artifact"] == lens.hash
    assert recorded["source"]["head"] == head.hash
    assert recorded["source"]["outputs"] == [0]
    assert "v" in recorded["tensor_sha256"]
    assert isinstance(recorded["tensor_sha256"]["v"], str) and recorded["tensor_sha256"]["v"]


# == design.md decision 5: "set_readout with a jlens source is rejected" =======================


def test_set_readout_with_a_jlens_source_is_rejected(linear_fixture: _Fixture) -> None:
    """`set_readout` needs the current downstream readout, which a `jlens` source's own site
    does not see (design.md decision 5) -- rejected with a clear error, not silently resolved
    the way `add`/`project_out` are."""
    lens = linear_fixture.lens([_BLOCK1], _PROJECTOR)
    head = linear_fixture.head(_PROJECTOR)

    specs = [
        {
            "site": _BLOCK1,
            "op": "set_readout",
            "where": "cls",
            "source": {"jlens": {"artifact": lens.hash, "head": head.hash, "outputs": [0]}},
            "params": {"target": [0.0] * 4},
        }
    ]

    with pytest.raises(ValueError, match="set_readout"):
        resolve_interventions(specs, model=linear_fixture.model, store=linear_fixture.store)
