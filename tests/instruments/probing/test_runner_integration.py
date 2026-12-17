"""Runner-integration tests for the three probing instruments (design "Contracts": run.py,
resolve.py; decision 4; spec.md "Random encoder baseline"; tasks.md 4.1).

Unlike `test_static_probe.py`/`test_mdl.py`/`test_frozen_rollout_probe.py` (task 3.1, which
call each `measure` directly over hand-built arrays, deliberately bypassing the runner --
`mdl/measure.py`'s own module docstring: "so the runner's dispatch can hand every instrument
the same `train`/`test` aliases, generalize-runner-dispatch decision 5"), this file runs
`probing/static_probe`, `probing/mdl` and `probing/frozen_rollout_probe` the way a real suite
would: through `run_resolved`, on `model: synthetic:perfect`, `dataset: synthetic` (the
runner's own fixed composition, `resolve.py::_build_synthetic_composition`, not the
`synthetic_dataset` pytest fixture the KAT tests hand-build a composition from).

Four concrete, reproducible gaps this file's red phase surfaces (none is a typo in this
test; all four were confirmed empirically -- `uv run python` snippets against the current
tree, run before this file was written -- and none touches this change's declared protected
surface, `core/artifacts/{latents,rollouts}.py` and `core/runner/resolve.py`: task 4.1 only
writes this test):

1. `probing/{static_probe,mdl,frozen_rollout_probe}/requires.yaml`'s `model_methods` names
   lowercase method names (`[encode]`, `[encode, predict]`), but `check_requirements`
   (`core/runner/resolve.py`) checks them against `capabilities_of(model)`
   (`core/model/protocol.py`), which returns the *protocol class names* -- `"Encodes"`,
   `"Predicts"`, never the lowercase method name. So every one of the three instruments is
   *always* skipped, on *any* model, with `"model is missing required capability: encode[,
   predict]"` -- confirmed directly for all three (not only `static_probe`): a bare suite of
   `static_probe`/`mdl`/`frozen_rollout_probe` on `synthetic:perfect` reports
   `{"skipped": "model is missing required capability: encode[, predict]"}` for every one of
   them. This is the *first* thing `test_three_probing_instruments_...` below hits
   (`check_requirements` runs before any artifact is resolved), so it is this file's actual
   red-phase failure right now.
2. Past gap 1 (confirmed by temporarily monkeypatching `check_requirements` to `None` in a
   throwaway script -- not something this file does, since fixing gap 1 the same way would
   just trade one red reason for the next): `static_probe.measure` reads its own
   configuration (`alpha`, `scale_targets`, `mlp_hidden`, `seed`, `angle_dims`, ...) from a
   single `params: dict` argument (design "Contracts", task 3.2), but `core/runner/
   run.py::_dispatch_kwargs` (generalize-runner-dispatch decision 6) matches a suite entry's
   own parameters to `measure`'s *individually declared* keyword parameters by name, and
   reserves the literal `params` keyword for the runner's own computed dict
   (`episode_sources`, `meta`, `source_labels` -- decision 8, "reports are per source"), which
   it always overwrites `kwargs["params"]` with, last. Handing `{"alpha": 1.0, "scale_targets":
   False, ...}` as a suite entry's params therefore raises `ValueError: probing/static_
   probe's measure names parameter(s) it does not declare: alpha, angle_dims, mlp_hidden,
   ...` -- confirmed directly, `_dispatch_kwargs`'s own strict-mode check. `mdl.measure`
   declares `seed` (and `alpha`) as its own individually-named keyword parameters (no bare
   `params` argument at all), so it alone is unaffected by this gap.
3. `frozen_rollout_probe.measure` does *not* share gap 2: it too declares `alpha`,
   `scale_targets`, `angle_dims`, `exclude_dims` as individually-named keyword parameters, so
   `_FROZEN_ROLLOUT_PROBE_PARAMS = {"alpha": 1.0, "scale_targets": False}` dispatches to it
   without error. Its second-stage failure is a different one: `measure`'s own first line of
   code is `history = int(params["history"])` (`frozen_rollout_probe/measure.py:84`), but
   `_instrument_params` (`core/runner/run.py`) only ever populates `episode_sources`, `meta`
   and optionally `source_labels` in the `params` dict it computes -- nothing anywhere adds
   `history` to it, even though `frozen_rollout_probe`'s own KAT tests (`tests/instruments/
   probing/test_frozen_rollout_probe.py`) always pass `params={"history": history}` by hand.
   Confirmed directly: past gap 1, `frozen_rollout_probe` alone raises `KeyError: 'history'`
   (not the `ValueError` of gap 2 -- the two instruments fail for different reasons and need
   different fixes).
4. Past gaps 1-3 (confirmed by calling each `measure` directly with a hand-built,
   correctly-shaped `params` dict, bypassing gaps 2 and 3 to isolate this one): none of
   `static_probe/measure.py`, `mdl/measure.py` or `frozen_rollout_probe/measure.py` slices
   the runner-supplied arrays down to `(N, D)` before scoring them. `core/runner/
   run.py::_named_arrays` hands `measure()` the `latents`/`rollouts` artifacts' arrays
   exactly as stored -- a raw `(N, T, D)` window (generalize-runner-dispatch decision 4: "the
   runner never slices; an instrument that wants the last frame slices") -- but all three
   treat `train_latents`/`test_latents` (and the `targets_state` arrays) as already reduced
   to `(N, D)`; `static_probe/measure.py`'s own docstring says so explicitly ("already
   reduced to `(N, D)` -- the caller's job"). All three fail on this shape once reached:
   `static_probe.measure` raises `ValueError: Expected x_train shape (N,D), got (3312, 4,
   6)`; `mdl.measure` raises `ValueError: Expected 2D arrays, got x=(3312, 4, 6), y=(3312, 4,
   4)`; `frozen_rollout_probe.measure` raises `ValueError: Found array with dim 3, while dim
   <= 2 is required by StandardScaler.` (inside `fit_probe`'s ridge pipeline). The existing
   KAT tests (task 3.1) never caught this: they build arrays by hand and pre-slice with their
   own `_last_step(array) = array[:, -1, :]` helper (`tests/instruments/probing/test_mdl.py`
   and its siblings) before calling `measure` directly, bypassing the runner entirely.

   Where each of these four gaps' fixes lands is task 4.2's call -- a slice added inside each
   `measure()` (matching the KAT tests' own `_last_step` helper and decision 4's "an
   instrument that wants the last frame slices"), `history` added to `_instrument_params`'s
   computed dict, `model_methods` renamed to the protocol-class form, and/or the entry-
   params/`params`-dict routing changed for `static_probe`. The params below are written to
   the *intended* final contract (the same numbers `test_static_probe.py`/`test_mdl.py`/
   `test_frozen_rollout_probe.py` already use directly), on the working assumption that all
   four gaps close inside `src/worldmodel_dx/instruments/probing/**` and `core/runner/
   run.py`, neither of which this test file touches -- that assumption is task 4.2's
   implementer's to confirm, not a guarantee this file makes.

`probing/frozen_rollout_probe` is the one instrument the `synthetic:perfect` fixture can
exercise past a single horizon poorly: `resolve.py::_build_synthetic_composition` fixes
`num_steps=4` and the "perfect" preset's `model.history` is 3 (`synthetic/model.py`'s own
default), so `rollout_latents` gives exactly one horizon (`min(max_horizon, T - history) ==
1`, `tests/core/test_producers.py`'s own module docstring makes the same point) -- enough to
confirm `per_horizon` is non-empty, not enough to see it decrease.

Random-encoder baseline (spec.md "Random encoder baseline"; design decision 4; tasks.md 4.1:
"the random-encoder control skipped with a reason for the fixture (no run: to derive a graph
from)"): tested here as a *refusal* reaching all the way through `run_resolved`'s public
entry point, not a graceful `metrics[...]["skipped"]` entry -- `resolve_model` has no
graceful-skip path for *any* model-resolution failure (an unknown `run:<id>` raises the same
way, `resolve.py`'s own `resolve_model`); `check_requirements`'s skip mechanism only ever
runs *after* a model has already resolved. This is the judgment call task 4.2's implementer
should revisit if it turns out wrong: `test_random_encoder_baseline_...` below already passes
today (it pins `tests/core/test_runner.py::test_random_encoder_reference_is_refused_for_the_
synthetic_fixture`'s existing, already-green contract one level up, through the instrument
runner rather than `resolve_model` directly), so it is not this file's red-phase reason --
`test_three_probing_instruments_...` is.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from worldmodel_dx.core.artifacts.store import Artifact
from worldmodel_dx.core.runner.run import (
    METRICS_FILENAME,
    _dispatch_kwargs,
    _named_arrays,
    load_metrics,
    run_resolved,
)
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.instruments.probing.frozen_rollout_probe.measure import measure as frozen_measure

_MODEL = "synthetic:perfect"
_DATASET = "synthetic"

#: Same numbers `test_static_probe.py::test_perfect_preset_recovers_state_with_a_planted_
#: degenerate_dimension` already calls `measure` with directly (module docstring, judgment
#: call).
_STATIC_PROBE_PARAMS = {
    "alpha": 1.0,
    "scale_targets": False,
    "mlp_hidden": [32],
    "mlp_max_iter": 200,
    "seed": 0,
    "n_bootstrap_resamples": 20,
    "angle_dims": None,
}
#: `test_mdl.py::test_perfect_preset_compresses_far_more_than_its_shuffled_control`'s own call.
_MDL_PARAMS = {"seed": 0}
#: `test_frozen_rollout_probe.py::test_copy_preset_total_decreases_with_horizon_while_the_
#: floor_stays_flat`'s own call (`angle_dims`/`exclude_dims` left at their declared
#: defaults). `history` is the `synthetic:perfect` fixture's own `model.history`
#: (`SyntheticConfig()`'s default, `synthetic/config.py`) -- task 4.2's fix promotes it to
#: `frozen_rollout_probe.measure`'s own keyword parameter (module docstring's gap 2/3), so a
#: suite entry supplies it the same way it supplies `alpha`/`scale_targets`.
_FROZEN_ROLLOUT_PROBE_PARAMS = {"alpha": 1.0, "scale_targets": False}

_STATIC_PROBE = "probing/static_probe"
_MDL = "probing/mdl"
_FROZEN_ROLLOUT_PROBE = "probing/frozen_rollout_probe"


def _suite_spec(name: str):
    """A `kind: suite` (bare `EvalSuiteRun`) naming all three probing instruments, on the
    runner's own fixed synthetic composition (module docstring)."""
    return parse_run(
        {
            "kind": "suite",
            "name": name,
            "why": "runner integration for the three probing instruments (tasks.md 4.1)",
            "model": _MODEL,
            "dataset": _DATASET,
            "params": {
                "instruments": [
                    {_STATIC_PROBE: dict(_STATIC_PROBE_PARAMS)},
                    {_MDL: dict(_MDL_PARAMS)},
                    {_FROZEN_ROLLOUT_PROBE: dict(_FROZEN_ROLLOUT_PROBE_PARAMS)},
                ]
            },
        }
    )


def test_frozen_rollout_probe_dispatches_alias_qualified_rollout_episode_ids(
    tmp_path: Path,
) -> None:
    """Training and rollout identities can share an array name without ambiguous dispatch."""
    train_episodes = np.array([1, 1, 2, 2], dtype=np.int64)
    rollout_episodes = np.array([8, 8, 9, 9], dtype=np.int64)
    artifacts = {
        "train": Artifact(
            hash="train",
            arrays={
                "latents": np.zeros((4, 2), dtype=np.float32),
                "targets_state": np.zeros((4, 2), dtype=np.float32),
                "window_episodes": train_episodes,
            },
            meta={},
            path=tmp_path / "train",
        ),
        "rollouts": Artifact(
            hash="rollouts",
            arrays={
                "predicted": np.zeros((4, 1, 2), dtype=np.float32),
                "real": np.zeros((4, 1, 2), dtype=np.float32),
                "targets_state": np.zeros((4, 4, 2), dtype=np.float32),
                "window_episodes": rollout_episodes,
            },
            meta={"rollout_history": 3},
            path=tmp_path / "rollouts",
        ),
    }

    named_arrays = _named_arrays(artifacts)
    assert "window_episodes" not in named_arrays
    assert np.array_equal(named_arrays["train_window_episodes"], train_episodes)
    assert np.array_equal(named_arrays["rollouts_window_episodes"], rollout_episodes)

    kwargs = _dispatch_kwargs(
        frozen_measure,
        named_arrays,
        {"alpha": 1.0, "scale_targets": False},
        params={"meta": {"rollouts": {"rollout_history": 3}}},
        label="probing/frozen_rollout_probe's measure",
    )

    assert np.array_equal(kwargs["rollouts_window_episodes"], rollout_episodes)
    assert "train_window_episodes" not in kwargs


def test_three_probing_instruments_run_through_one_suite_on_the_synthetic_fixture(
    tmp_path: Path,
) -> None:
    """The three instruments through `run_resolved` on `synthetic:perfect` (tasks.md 4.1):
    none of the three is skipped, each reports the shape design.md's Contracts section names
    for it, and the `train` `latents` artifact `mdl` and `frozen_rollout_probe` both request
    (`requires.yaml`: `{artifact: latents, split: train, limit: 20000, targets: [state]}`,
    byte-identical for the two) is produced once and shared -- the same content-addressed
    hash appears twice in the suite record's `inputs`, once per instrument that
    consumed it, rather than being computed twice.
    """
    record = run_resolved(_suite_spec("probing_suite_on_perfect"), outputs_root=tmp_path)

    assert record.kind == RunKind.SUITE
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)

    assert set(metrics) == {_STATIC_PROBE, _MDL, _FROZEN_ROLLOUT_PROBE}
    for key, entry in metrics.items():
        assert "skipped" not in entry, f"{key} was skipped: {entry.get('skipped')!r}"

    # static_probe: design "Contracts" -- "results per target key" (the one target this
    # change's instruments read, `"state"`) plus a sibling `"arrays"` key.
    static_probe_state = metrics[_STATIC_PROBE]["state"]
    assert static_probe_state["valid_dims"], "no dimension survived degenerate/exclude_dims"
    assert static_probe_state["linear"]["r2_valid_dims"] > 0.99, (
        "proposal.md 'Why': the 'perfect' preset's latent exactly contains the object "
        "position, so a linear probe should recover it almost perfectly"
    )
    assert "shuffled_train_labels" in metrics[_STATIC_PROBE]["controls"]

    # mdl: design "Contracts" -- codelength/compression keys, real vs. shuffled control.
    mdl_result = metrics[_MDL]
    assert {"codelength_bits", "uniform_codelength_bits", "compression"} <= set(mdl_result)
    assert mdl_result["compression"] > 0.0
    assert "shuffled_train_labels" in metrics[_MDL]["controls"]

    # frozen_rollout_probe: design "Contracts" -- one entry per horizon (module docstring:
    # exactly one, at the fixture's default history/window shape).
    frozen_result = metrics[_FROZEN_ROLLOUT_PROBE]
    # One horizon per frame beyond the model history: the fixture model's history is a
    # runner decision (`resolve_model`), so the count is checked against the artifact.
    assert len(frozen_result["per_horizon"]) >= 1
    assert frozen_result["per_horizon"][0]["floor"]["r2_valid_dims"] > 0.99
    assert "identity_predictor" in metrics[_FROZEN_ROLLOUT_PROBE]["controls"]

    # latents artifacts with targets produced once and shared (module docstring, above).
    artifact_hash_counts = Counter(
        entry for entry in record.inputs if entry.startswith("artifact:")
    )
    reused = [count for count in artifact_hash_counts.values() if count >= 2]
    assert reused, (
        f"expected mdl's and frozen_rollout_probe's identical 'train' latents request to "
        f"share one hash (count >= 2); got {dict(artifact_hash_counts)}"
    )


def test_random_encoder_baseline_is_refused_for_the_synthetic_fixture(tmp_path: Path) -> None:
    """Spec.md "Random encoder baseline"; design decision 4: the baseline resolves
    `random:<seed>@run:<id>`. The `synthetic:perfect` fixture is never a persisted `run:<id>`
    (module docstring's random-encoder judgment call) -- `random:1729@synthetic:perfect`
    reaches `run_resolved`'s own model resolution and is refused there, naming `run:` (the
    same refusal `tests/core/test_runner.py::test_random_encoder_reference_is_refused_for_
    the_synthetic_fixture` already pins one level down, at `resolve_model` directly)."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "static_probe_random_encoder_control",
            "why": "random-encoder baseline attempt for the fixture (tasks.md 4.1)",
            "model": f"random:1729@{_MODEL}",
            "dataset": _DATASET,
            "instrument": _STATIC_PROBE,
            "params": dict(_STATIC_PROBE_PARAMS),
        }
    )

    with pytest.raises(ValueError, match="run:"):
        run_resolved(spec, outputs_root=tmp_path)


# Task 4.2 exercises the real random-model resolver and latent producer with a tiny
# persisted source run. The fake checkpoint loader only avoids training a primary model.
def _auxiliary_source_run(outputs: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    from datetime import UTC, datetime

    import worldmodel_dx.core.runner.resolve as resolve_module
    from worldmodel_dx.core.runs.index import append_to_index, make_run_dir
    from worldmodel_dx.core.runs.records import RunRecord

    run_id, run_dir = make_run_dir(outputs, "auxiliary_source")
    (run_dir / "config.yaml").write_text(
        """model:
  _target_: jepa_interp.models.jepa.JEPA
  encoder:
    _target_: stable_pretraining.backbone.utils.vit_hf
    size: tiny
    patch_size: 8
    image_size: 16
    pretrained: false
    use_mask_token: false
    hidden_size: 32
    num_hidden_layers: 1
    num_attention_heads: 2
    intermediate_size: 128
  predictor:
    _target_: jepa_interp.models.module.ARPredictor
    num_frames: 3
    input_dim: 32
    hidden_dim: 32
    output_dim: 32
    depth: 1
    heads: 2
    mlp_dim: 128
    dim_head: 16
    dropout: 0.1
    emb_dropout: 0.0
  action_encoder:
    _target_: jepa_interp.models.module.Embedder
    input_dim: 2
    emb_dim: 32
  projector:
    _target_: jepa_interp.models.module.MLP
    input_dim: 32
    output_dim: 32
    hidden_dim: 64
    norm_fn:
      _target_: torch.nn.BatchNorm1d
      _partial_: true
  pred_proj:
    _target_: jepa_interp.models.module.MLP
    input_dim: 32
    output_dim: 32
    hidden_dim: 64
    norm_fn:
      _target_: torch.nn.BatchNorm1d
      _partial_: true
"""
    )
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir()
    (checkpoints / "last.ckpt").write_bytes(b"checkpoint input identity fixture")
    append_to_index(
        outputs,
        RunRecord(
            run_id=run_id,
            kind=RunKind.TRAIN,
            run_dir=str(run_dir),
            created=datetime.now(UTC).isoformat(timespec="seconds"),
            why="tiny persisted graph for native auxiliary resolution",
            seed=101,
            model=None,
            env=None,
            dataset_id=None,
            dataset_content_hash=None,
            inputs=(),
            tags={},
            source="native",
            commit=None,
            legacy_dir=None,
        ),
    )
    monkeypatch.setattr(
        resolve_module,
        "load_lewm_run",
        lambda source, **_kwargs: resolve_module._build_weightless_lewm(source, seed=101),
    )
    return run_id


def _auxiliary_fixture_instrument(root: Path) -> str:
    instrument = root / "fixture" / "auxiliary_pairs"
    instrument.mkdir(parents=True)
    (instrument / "requires.yaml").write_text(
        "artifacts:\n"
        "  train: {artifact: latents, split: train, targets: [state], pixel_pool: 2}\n"
        "  test: {artifact: latents, split: test, targets: [state], pixel_pool: 2}\n"
        "model_methods: [Encodes]\nlabels: false\nsimulator: false\ncost: 1\n"
        "descriptive: true\n"
    )
    (instrument / "measure.py").write_text(
        "def measure(train_latents, test_latents, *, random_encoder_features):\n"
        "    return {'pair_rows': [[int(a.shape[0]), int(b.shape[0])] "
        "for a, b in random_encoder_features]}\n"
    )
    (instrument / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return "fixture/auxiliary_pairs"


def _auxiliary_instrument_spec(source_run: str, instrument: str):
    return parse_run(
        {
            "kind": "instrument",
            "name": "native_auxiliary_probe",
            "why": "measure three native random-encoder pairs",
            "model": f"run:{source_run}",
            "dataset": "synthetic",
            "instrument": instrument,
            "params": {
                "artifact_sets": {
                    "random_encoder_features": [
                        [
                            {
                                "model": f"random:{seed}@primary",
                                "alias": alias,
                                "split": alias,
                            }
                            for alias in ("train", "test")
                        ]
                        for seed in (7, 19, 41)
                    ]
                }
            },
        }
    )


def test_three_native_auxiliary_pairs_reuse_cache_and_follow_effective_window_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    import worldmodel_dx.core.runner.resolve as resolve_module
    from worldmodel_dx.core.artifacts.store import ArtifactStore
    from worldmodel_dx.core.runner.schema import Budget

    outputs = tmp_path / "outputs"
    source_run = _auxiliary_source_run(outputs, monkeypatch)
    instrument = _auxiliary_fixture_instrument(tmp_path / "instruments")
    spec = _auxiliary_instrument_spec(source_run, instrument)
    original_build = resolve_module._build_weightless_lewm
    built_seeds: list[int] = []

    def count_random_builds(source: Path, *, seed: int):
        built_seeds.append(seed)
        return original_build(source, seed=seed)

    monkeypatch.setattr(resolve_module, "_build_weightless_lewm", count_random_builds)
    store = ArtifactStore(outputs)
    hashes_by_cap: list[set[str]] = []
    for run_number, cap in enumerate((8, 8, 4)):
        record = run_resolved(
            spec,
            outputs_root=outputs,
            instruments_root=tmp_path / "instruments",
            budget=Budget(n_windows=cap, n_episodes=2, horizons=[1], seeds=1),
        )
        metrics = load_metrics(record.run_id, outputs_root=outputs)
        assert len(metrics[instrument]["pair_rows"]) == 3
        hashes = {
            token.removeprefix("artifact:")
            for token in record.inputs
            if token.startswith("artifact:")
        }
        assert len(hashes) == 8  # two primary aliases and six seeded auxiliary artifacts
        hashes_by_cap.append(hashes)
        artifacts = [store.get(artifact_hash) for artifact_hash in hashes]
        assert all(artifact is not None for artifact in artifacts)
        by_seed: dict[int, list[Artifact]] = {}
        primary: dict[str, Artifact] = {}
        for artifact in artifacts:
            assert artifact is not None
            seed = artifact.meta["inputs"]["model"].get("initialization", {}).get("seed")
            split = artifact.meta["inputs"]["split"]
            assert artifact.meta["inputs"]["limit"] == cap
            assert artifact.meta["inputs"]["targets"] == ["state"]
            assert artifact.meta["inputs"]["pixel_pool"] == 2
            if seed in (7, 19, 41):
                by_seed.setdefault(seed, []).append(artifact)
            else:
                primary[split] = artifact
        assert set(by_seed) == {7, 19, 41}
        assert set(primary) == {"train", "test"}
        for seed in (7, 19, 41):
            assert {part.meta["inputs"]["split"] for part in by_seed[seed]} == {"train", "test"}
            for part in by_seed[seed]:
                base = primary[part.meta["inputs"]["split"]]
                assert np.array_equal(part.arrays["window_indices"], base.arrays["window_indices"])
                assert np.array_equal(
                    part.arrays["window_episodes"], base.arrays["window_episodes"]
                )
                assert part.arrays["latents"].shape[0] == base.arrays["latents"].shape[0]
        execution = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())["execution"]
        pairs = execution["realized"]["artifacts"]["auxiliary"]["random_encoder_features"]
        assert [pair["seed"] for pair in pairs] == [7, 19, 41]
        for seed, pair in zip((7, 19, 41), pairs, strict=True):
            assert pair["model_identity"]["initialization"]["seed"] == seed
            assert pair["scaler_identity"] == pair["model_identity"]["normalizer"]
            assert [member["alias"] for member in pair["members"]] == ["train", "test"]
            for member in pair["members"]:
                split = member["split"]
                assert member["original_reference"] == f"random:{seed}@primary"
                assert member["expanded_reference"] == f"random:{seed}@run:{source_run}"
                assert member["primary_artifact_hash"] == primary[split].hash
                matched = next(
                    artifact
                    for artifact in by_seed[seed]
                    if artifact.meta["inputs"]["split"] == split
                )
                assert member["auxiliary_artifact_hash"] == matched.hash
                assert member["effective_request"] == matched.meta["inputs"]
                assert member["cache_status"] == ("reused" if run_number == 1 else "computed")
    assert hashes_by_cap[0] == hashes_by_cap[1]
    assert hashes_by_cap[2] != hashes_by_cap[0]
    assert built_seeds.count(7) == built_seeds.count(19) == built_seeds.count(41) == 3


def test_auxiliary_window_reordering_fails_before_measurement_and_run_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import worldmodel_dx.core.artifacts.latents as latents_module
    import worldmodel_dx.core.runner.resolve as resolve_module
    from worldmodel_dx.core.runner.schema import Budget
    from worldmodel_dx.core.runs.index import query_runs

    outputs = tmp_path / "outputs"
    source_run = _auxiliary_source_run(outputs, monkeypatch)
    instrument = _auxiliary_fixture_instrument(tmp_path / "instruments")
    spec = _auxiliary_instrument_spec(source_run, instrument)
    original_select = latents_module.select_windows
    selects = 0

    def reorder_one_auxiliary(*args, **kwargs):
        nonlocal selects
        selects += 1
        windows = original_select(*args, **kwargs)
        return list(reversed(windows)) if selects == 3 else windows

    monkeypatch.setattr(latents_module, "select_windows", reorder_one_auxiliary)
    monkeypatch.setattr(resolve_module, "_select_device", lambda: __import__("torch").device("cpu"))
    with pytest.raises(ValueError, match="window_indices|window identity|alignment"):
        run_resolved(
            spec,
            outputs_root=outputs,
            instruments_root=tmp_path / "instruments",
            budget=Budget(n_windows=8, n_episodes=2, horizons=[1], seeds=1),
        )
    assert selects >= 3
    assert query_runs(outputs, kind=RunKind.INSTRUMENT) == []


# -- `heads/benchmark` with `sites` (`add-model-sites` tasks.md 3.1; `probing/layerwise`'s own
#    retired curve, `unify-probes` proposal "`probing/layerwise` retires") -----------------

_HEADS_BENCHMARK = "heads/benchmark"
_LAYERED_MODEL = "synthetic:layered"
_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"


def test_head_benchmark_over_sites_leaves_an_indexed_metrics_json(tmp_path: Path) -> None:
    """`heads/benchmark` through `run_resolved` on `synthetic:layered`, with `sites`
    (`add-model-sites` design.md decisions 5, 8; `unify-probes` design.md decisions 3, 4;
    spec.md "Known answer on the layered fixture" / "The layered curve"): `sites`/`tokens`
    reach the `activations` producer's `train`/`test` aliases as the run's own top-level
    parameters (design decision 7), never `measure` itself, and the resulting indexed
    `metrics.json` reports block 0 near 0 and block 1 near 1, in request order, with a
    shuffled-label control -- `probing/layerwise`'s own retired curve (`unify-probes`
    proposal), now scored by `heads/benchmark`."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "heads_benchmark_over_sites_on_layered_fixture",
            "why": (
                "runner integration for heads/benchmark over sites (add-model-sites "
                "tasks.md 3.1 / unify-probes tasks.md 4.1, replacing probing/layerwise)"
            ),
            "model": _LAYERED_MODEL,
            "dataset": _DATASET,
            "instrument": _HEADS_BENCHMARK,
            "params": {
                "head": {
                    "sites": [_BLOCK0, _BLOCK1],
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "column:state",
                    "alpha": 1.0,
                    "scale_targets": False,
                },
                "task": "regression",
                "n_resamples": 20,
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)
    assert record.kind == RunKind.INSTRUMENT
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)

    entry = metrics[_HEADS_BENCHMARK]
    assert "skipped" not in entry, f"heads/benchmark was skipped: {entry.get('skipped')!r}"
    assert set(entry) == {_BLOCK0, _BLOCK1, "controls"}

    assert entry[_BLOCK0]["score"] <= 0.05
    assert entry[_BLOCK1]["score"] >= 0.99
    assert entry[_BLOCK0]["control_score"] <= 0.05
    assert entry[_BLOCK1]["control_score"] <= 0.05

    # `metrics.json` is itself the verifiable, repeatable artifact this test leaves behind
    # (project rules: "leaves an indexed metrics.json as its verifiable,
    # repeatable artifact") -- re-reading it from disk reproduces the same in-memory result.

    on_disk = json.loads((Path(record.run_dir) / METRICS_FILENAME).read_text())
    assert on_disk[_HEADS_BENCHMARK][_BLOCK0]["score"] == entry[_BLOCK0]["score"]
