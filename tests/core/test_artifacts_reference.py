"""Reference test for the latents and rollouts producers (design "Contracts": latents.py,
rollouts.py; design "Verification": "Reference (ADR-0020, owner's machine, `slow`)"; spec.md
"Reference arrays reproduced" requirement, scenario "Source run"; `tasks.md` task 5.1;
ADR-0020).

Reproduces, with nothing but this port's own `core/artifacts` and `core/data` modules over the
real `pusht_weak_10k_64_swm__PushT-v1.lance` dataset in `WMDX_LEGACY_OUTPUTS`, two numbers the
origin codebase already published from the run `tp_pusht_4090_converge_20260616-221527`:

1. `test_compute_latents_reproduces_reference_test_features`. The probing run
   `probing/v1-h4v2-baseline` (`jepa_interp.probing.run_probe_experiment`, protocol `v1`) drew
   its probe's train and test windows from ONE `np.random.default_rng(cfg.seed)`: the train
   subsample (`probe.max_train_windows=20000`) first, then the test subsample
   (`probe.max_test_windows=12000`) -- "Subsampled AFTER the train subsample so the training
   draw is bit-identical to an uncapped run" (`run_probe_experiment.py`'s own comment) -- and
   stored the encoder's last-step embedding of every test window as `test_features`. This test
   replays exactly that draw order through `select_windows` (design decision 8: "a reference
   that replays a probing run draws the train subset first with the same generator, ... so the
   12000 test windows are the same ones"), encodes them with `compute_latents` and the model
   `load_lewm_run` rebuilds from the source run, and compares the last time-step of the
   resulting `(N, T, D)` latents to the stored `test_features`.

2. `test_rollout_latents_reproduces_reference_rollout_errors`. `evals.v1`'s rollout block
   (`_rollout_metrics` in `evals/v1.py`) reloaded the composition at `num_steps = history_size +
   max_horizon = 3 + 5 = 8` and rolled every test window (`composition_split_indices` order,
   uncapped) `max_horizon` steps, storing `rollout_error_real_h{1..5}` (per-window MSE of the
   free-running prediction against the real latent) and `rollout_error_copy_last_h{1..5}` (the
   persistence baseline). This test rebuilds the same `num_steps=8` composition, takes the
   first 512 test windows in that same order, and calls `rollout_latents` (`history=3`,
   `max_horizon=5`) directly on `compute_latents`' own per-window encoding -- design decision 5:
   `rollout_latents` is `checkpoint.py::compute_rollout_embeddings` ported line by line, and the
   five golden tests of `test_rollout_math.py` already pin its arithmetic; this test is only
   about feeding it the right real-dataset inputs.

   `action_stats` (design decision 9's risk "[Rollout reference needs the action z-score of the
   training composition]") gives the RAW per-step action column's `(mean, std)` -- 2 dims, one
   row per un-windowed environment step (`core/data/windows.py::column_stats` reads
   `dataset.get_col_data("action")`, which swm's `LanceDataset` returns at native, frameskip-
   independent resolution). The window `action` this composition's `frameskip=5` hands to a
   batch is instead the concatenation of 5 consecutive raw steps -- `(T, 10)`, row-major
   (verified directly against `get_col_data("action")`: window `action[0]` equals
   `raw[0:5].flatten()`). `LewmModel._scale_actions` z-scores that flattened window with
   whatever `action_scaler` it is given, so `mean.repeat(1, frameskip)` /
   `std.repeat(1, frameskip)` -- the SAME two raw-dim statistics copied into every one of the 5
   concatenated chunks -- is arithmetically identical to what the origin did: z-score each raw
   step with its own per-raw-dim stats, THEN concatenate 5 of them into one window action
   (`training/transforms.py::attach_input_transform`, applied before swm's windower runs).
   `action_scaler` is a plain attribute `LewmModel.__init__` sets (`adapter.py`); this test
   assigns it on the model `load_lewm_run` returns rather than changing that function's
   signature, which task 5.1 does not touch (protected surface: only `core/artifacts/`).

Both max-abs errors are asserted at most `1e-4` (design decision 9's tolerance: the reference
ran on a CUDA GPU with torch 2.12, this repository on CPU or MPS with torch 2.14, and bit
identity is not a property of the code across that gap -- the same tolerance
`test_lewm_reference.py` already uses) and printed for the change's ledger (task 5.2 records
them in `progress.md`). A value above the tolerance escalates to the owner (ADR-0020) rather
than a code change to match. Uses MPS when available (design "Risks": "[12000-window reference
takes minutes on CPU] -> slow, owner's machine; MPS when available").

`slow` and skipped outright (`pytest.skip`, not just the marker) when `WMDX_LEGACY_OUTPUTS` is
unset, the convention `tests/core/test_runs.py`, `test_lewm_reference.py`, `test_pusht_
reference.py` and `test_data_reference.py` already use, so CI -- which never sets it -- never
touches the stored outputs tree.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from worldmodel_dx.core.artifacts import latents as latents_module
from worldmodel_dx.core.artifacts.identity import tensor_identity
from worldmodel_dx.core.artifacts.latents import compute_latents, produce_latents
from worldmodel_dx.core.artifacts.rollouts import produce_rollouts, rollout_latents
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.artifacts.windows import select_windows, window_loader
from worldmodel_dx.core.data.composition import CompositionSpec, SourceSpec, load_composition
from worldmodel_dx.core.data.windows import action_stats, composition_split_indices
from worldmodel_dx.core.model.families.lewm.loading import load_lewm_run

_RUN_ID = "tp_pusht_4090_converge_20260616-221527"
_DATASET_RELPATH = Path("data") / "pusht_weak_10k_64_swm__PushT-v1.lance"
_PROBING_ARRAYS_RELPATH = Path("probing") / "v1-h4v2-baseline" / "arrays.npz"
_EVAL_ARRAYS_RELPATH = Path("eval") / "v1" / "arrays.npz"

_SEED = 0
_FRAMESKIP = 5
_BATCH_SIZE = 64
_MAX_ABS_ERROR = 1e-4

# Latents: probing/v1-h4v2-baseline's own config (metrics.json's probe_config, verified against
# this run) -- num_steps=4 comes from the run's own training config.yaml.
_LATENTS_NUM_STEPS = 4
_MAX_TRAIN_WINDOWS = 20000
_MAX_TEST_WINDOWS = 12000

# Rollouts: eval/v1's rollout block reloads at num_steps = history_size + max_horizon.
_HISTORY = 3
_MAX_HORIZON = 5
_ROLLOUT_NUM_STEPS = _HISTORY + _MAX_HORIZON
_ROLLOUT_N_WINDOWS = 512


def _resolve_device() -> torch.device:
    """MPS when available, else CPU (design "Risks": "MPS when available")."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _skip_unless_legacy_outputs() -> Path:
    legacy_outputs = os.environ.get("WMDX_LEGACY_OUTPUTS")
    if not legacy_outputs:
        pytest.skip("WMDX_LEGACY_OUTPUTS is not set")
    return Path(legacy_outputs)


@pytest.mark.slow
def test_compute_latents_reproduces_reference_test_features() -> None:
    """spec.md "Reference arrays reproduced": the float32 latents of the 12000 test windows
    selected as the origin did match the stored `test_features` within 1e-4 (module
    docstring, item 1)."""
    legacy_outputs = _skip_unless_legacy_outputs()
    dataset_path = legacy_outputs / _DATASET_RELPATH
    run_dir = legacy_outputs / "train" / _RUN_ID

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))],
        num_steps=_LATENTS_NUM_STEPS,
        frameskip=_FRAMESKIP,
    )
    dataset = load_composition(spec)

    rng = np.random.default_rng(_SEED)
    # The train draw is never used below; it only has to consume the same random state the
    # origin's train subsample consumed before its test subsample (design decision 8).
    select_windows(dataset, "train", limit=_MAX_TRAIN_WINDOWS, rng=rng)
    test_windows = select_windows(dataset, "test", limit=_MAX_TEST_WINDOWS, rng=rng)
    assert len(test_windows) == _MAX_TEST_WINDOWS

    device = _resolve_device()
    model = load_lewm_run(run_dir, device=str(device))

    loader = window_loader(dataset, test_windows, batch_size=_BATCH_SIZE)
    latents, window_episodes, window_indices = compute_latents(model, loader, device=device)
    assert [int(i) for i in window_indices] == test_windows
    last_step = latents[:, -1, :]

    reference = np.load(run_dir / _PROBING_ARRAYS_RELPATH)
    test_features = reference["test_features"]
    assert last_step.shape == test_features.shape

    # The two independent codebases assign the very same window to the very same episode --
    # a correctness signal a numeric near-match alone could not catch (e.g. an off-by-one in
    # window order that happened to still be close in latent space).
    assert [int(e) for e in window_episodes] == [int(e) for e in reference["window_episodes"]]

    max_abs_error = float(np.abs(last_step - test_features).max())
    print(f"latents: max abs error to reference test_features: {max_abs_error:.3e}")
    assert max_abs_error <= _MAX_ABS_ERROR


@pytest.mark.slow
def test_rollout_latents_reproduces_reference_rollout_errors() -> None:
    """spec.md "Reference arrays reproduced": the per-horizon rollout errors of the first 512
    long test windows match the stored `rollout_error_real`/`rollout_error_copy_last` within
    1e-4 (module docstring, item 2)."""
    legacy_outputs = _skip_unless_legacy_outputs()
    dataset_path = legacy_outputs / _DATASET_RELPATH
    run_dir = legacy_outputs / "train" / _RUN_ID

    spec = CompositionSpec(
        sources=[SourceSpec(str(dataset_path))],
        num_steps=_ROLLOUT_NUM_STEPS,
        frameskip=_FRAMESKIP,
    )
    dataset = load_composition(spec)

    test_pool = composition_split_indices(dataset, "test")
    windows = test_pool[:_ROLLOUT_N_WINDOWS]
    assert len(windows) == _ROLLOUT_N_WINDOWS

    # Raw per-step action stats over train episodes (module docstring: action_stats reads the
    # frameskip-independent get_col_data column), tiled to the frameskip-flattened window
    # width the model's action_scaler actually normalizes (module docstring's derivation).
    mean, std = action_stats(dataset, spec)
    action_mean = mean.repeat(1, spec.frameskip)
    action_std = std.repeat(1, spec.frameskip)

    device = _resolve_device()
    model = load_lewm_run(run_dir, device=str(device))
    model.action_scaler = (action_mean.to(device), action_std.to(device))

    predicted_parts: list[torch.Tensor] = []
    real_parts: list[torch.Tensor] = []
    copy_last_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in window_loader(dataset, windows, batch_size=_BATCH_SIZE):
            pixels = batch["pixels"].to(device)
            actions = batch["action"].to(device)
            latents = model.encode(pixels).to(torch.float32)
            rollout = rollout_latents(
                model, latents, actions, history=_HISTORY, max_horizon=_MAX_HORIZON
            )
            horizons = sorted(rollout)
            predicted_parts.append(
                torch.stack([rollout[h]["predicted"] for h in horizons], dim=1).cpu()
            )
            real_parts.append(torch.stack([rollout[h]["real"] for h in horizons], dim=1).cpu())
            copy_last_parts.append(rollout[horizons[0]]["copy_last"].cpu())
    predicted = torch.cat(predicted_parts, dim=0).numpy()
    real = torch.cat(real_parts, dim=0).numpy()
    copy_last = torch.cat(copy_last_parts, dim=0).numpy()
    assert predicted.shape == (_ROLLOUT_N_WINDOWS, _MAX_HORIZON, predicted.shape[-1])
    assert real.shape == predicted.shape
    assert copy_last.shape == (_ROLLOUT_N_WINDOWS, predicted.shape[-1])

    reference = np.load(run_dir / _EVAL_ARRAYS_RELPATH)
    episode_ids = [dataset.clip_indices[i][0] for i in windows]
    reference_episodes = [int(e) for e in reference["rollout_episodes"][:_ROLLOUT_N_WINDOWS]]
    assert episode_ids == reference_episodes

    max_abs_error = 0.0
    for h in range(1, _MAX_HORIZON + 1):
        mse_predicted = ((predicted[:, h - 1] - real[:, h - 1]) ** 2).mean(axis=-1)
        mse_copy_last = ((copy_last - real[:, h - 1]) ** 2).mean(axis=-1)
        reference_predicted = reference[f"rollout_error_real_h{h}"][:_ROLLOUT_N_WINDOWS]
        reference_copy_last = reference[f"rollout_error_copy_last_h{h}"][:_ROLLOUT_N_WINDOWS]

        error_predicted = float(np.abs(mse_predicted - reference_predicted).max())
        error_copy_last = float(np.abs(mse_copy_last - reference_copy_last).max())
        print(
            f"rollouts h={h}: max abs error predicted={error_predicted:.3e} "
            f"copy_last={error_copy_last:.3e}"
        )
        max_abs_error = max(max_abs_error, error_predicted, error_copy_last)

    print(f"rollouts: overall max abs error to reference rollout errors: {max_abs_error:.3e}")
    assert max_abs_error <= _MAX_ABS_ERROR


_NATIVE_INDEX_HASHES = {
    "latents_train": "dea4481e30d7c3a376294268b8a59ecda52f7ba447671f864ab8da737d34fe69",
    "latents_test": "5aaefa320e9938761a06e8c4cd322195d78037c008c7d16db84b825cb9a36186",
    "rollouts_test": "6ba6dd3728ac3bedd844a83e365d21b8dff7b517d93f509ceb38aa75457ca716",
}
_SOURCE_SHA256 = {
    "config.yaml": "a6f34065cce39fd64dee5877a5a7d46b45afbae2ecaee6f4bc8bc0b52dceb38a",
    "epoch=048-val_pred_mse=0.0226.ckpt": "".join(
        ("0e890edcdc4b2f17f4c8b9e21055e6dc", "6599b1dd30d87884710181729c4b35f9")
    ),
    "probing/v1-h4v2-baseline/arrays.npz": "".join(
        ("db7cc8398e128964a57da169bf1d139e", "aeb405ed1b0827d7ef18111698327744")
    ),
    "eval/v1/arrays.npz": "82b81343eb14ccfb373ae08dd047ad188a6e0c29857f71f4bb97524af5cf2e42",
}


def _ordered_indices_hash(indices: list[int]) -> str:
    payload = json.dumps(indices, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _assert_cache_equal(first, second) -> None:
    assert first.hash == second.hash
    first_semantic = {
        key: value for key, value in first.meta.items() if key not in {"pinned", "last_used"}
    }
    second_semantic = {
        key: value for key, value in second.meta.items() if key not in {"pinned", "last_used"}
    }
    assert first_semantic == second_semantic
    assert first.arrays.keys() == second.arrays.keys()
    for key, value in first.arrays.items():
        assert value.dtype == second.arrays[key].dtype
        assert value.shape == second.arrays[key].shape
        np.testing.assert_array_equal(value, second.arrays[key])


@pytest.mark.slow
def test_native_producers_reproduce_reference_and_cache_exact_populations(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native producers bind preregistered real populations and preserve all cache paths."""
    legacy_outputs = _skip_unless_legacy_outputs()
    run_dir = legacy_outputs / "train" / _RUN_ID
    source_paths = {
        "config.yaml": run_dir / "config.yaml",
        "epoch=048-val_pred_mse=0.0226.ckpt": (
            run_dir / "checkpoints" / "epoch=048-val_pred_mse=0.0226.ckpt"
        ),
        "probing/v1-h4v2-baseline/arrays.npz": run_dir / _PROBING_ARRAYS_RELPATH,
        "eval/v1/arrays.npz": run_dir / _EVAL_ARRAYS_RELPATH,
    }
    for name, path in source_paths.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == _SOURCE_SHA256[name], f"preregistered source hash changed: {name}"

    data_path = legacy_outputs / _DATASET_RELPATH
    latent_spec = CompositionSpec(
        sources=[SourceSpec(str(data_path))], num_steps=_LATENTS_NUM_STEPS, frameskip=_FRAMESKIP
    )
    rollout_spec = CompositionSpec(
        sources=[SourceSpec(str(data_path))], num_steps=_ROLLOUT_NUM_STEPS, frameskip=_FRAMESKIP
    )
    latent_data = load_composition(latent_spec)
    rollout_data = load_composition(rollout_spec)
    assert latent_data.sources[0].manifest.content_hash == (
        "sha256:7dc60b4a8bc776595316c2b478ecc9a02b720bd74cf08af65aa5a7c2d43dcb00"
    )

    rng = np.random.default_rng(_SEED)
    train_windows = select_windows(latent_data, "train", limit=_MAX_TRAIN_WINDOWS, rng=rng)
    latent_windows = select_windows(latent_data, "test", limit=_MAX_TEST_WINDOWS, rng=rng)
    rollout_windows = composition_split_indices(rollout_data, "test")[:_ROLLOUT_N_WINDOWS]
    assert _ordered_indices_hash(train_windows) == _NATIVE_INDEX_HASHES["latents_train"]
    assert _ordered_indices_hash(latent_windows) == _NATIVE_INDEX_HASHES["latents_test"]
    assert _ordered_indices_hash(rollout_windows) == _NATIVE_INDEX_HASHES["rollouts_test"]

    device = torch.device("cpu")
    model = load_lewm_run(
        run_dir,
        checkpoint=source_paths["epoch=048-val_pred_mse=0.0226.ckpt"],
        device=str(device),
        expected_config_sha256=_SOURCE_SHA256["config.yaml"],
        expected_checkpoint_sha256=_SOURCE_SHA256["epoch=048-val_pred_mse=0.0226.ckpt"],
    )
    mean, std = action_stats(rollout_data, rollout_spec)
    model.action_scaler = (mean.repeat(1, _FRAMESKIP), std.repeat(1, _FRAMESKIP))
    model_identity = {
        "run_id": _RUN_ID,
        "config_sha256": _SOURCE_SHA256["config.yaml"],
        "checkpoint_sha256": _SOURCE_SHA256["epoch=048-val_pred_mse=0.0226.ckpt"],
    }
    scaler_mean, scaler_std = model.action_scaler
    rollout_model_identity = {
        **model_identity,
        "action_scaler": {
            "kind": "zscore",
            "mean": tensor_identity(scaler_mean),
            "std": tensor_identity(scaler_std),
        },
    }

    raw_latents: list[np.ndarray] = []
    original_compute = latents_module.compute_latents

    def capture_compute(*args, **kwargs):
        result = original_compute(*args, **kwargs)
        raw_latents.append(result[0])
        return result

    monkeypatch.setattr(latents_module, "compute_latents", capture_compute)
    latent_store = ArtifactStore(tmp_path / "latents")
    latent_kwargs = dict(
        model=model,
        model_identity=model_identity,
        dataset=latent_data,
        spec=latent_spec,
        split="test",
        limit=None,
        seed=_SEED,
        device=device,
        selected_windows=latent_windows,
    )
    latents_cold = produce_latents(store=latent_store, **latent_kwargs)
    assert latents_cold.cache_status == "computed"
    print(
        f"native latents artifact hash={latents_cold.hash}, "
        f"dtype={latents_cold.arrays['latents'].dtype}"
    )
    assert len(raw_latents) == 1
    assert raw_latents[0].dtype == np.float32
    reference_probe = np.load(run_dir / _PROBING_ARRAYS_RELPATH)
    float32_last_step = raw_latents[0][:, -1, :]
    assert float32_last_step.shape == reference_probe["test_features"].shape
    assert [int(i) for i in latents_cold.arrays["window_indices"]] == latent_windows
    assert [int(e) for e in latents_cold.arrays["window_episodes"]] == [
        int(e) for e in reference_probe["window_episodes"]
    ]
    latent_error = float(np.abs(float32_last_step - reference_probe["test_features"]).max())
    print(f"native latents float32: max abs error={latent_error:.3e}")
    assert latent_error <= _MAX_ABS_ERROR
    np.testing.assert_array_equal(latents_cold.arrays["latents"], raw_latents[0].astype(np.float16))
    assert latents_cold.meta["inputs"]["selected_windows"] == latent_windows

    latents_warm = produce_latents(store=latent_store, **latent_kwargs)
    latents_disk = produce_latents(
        store=ArtifactStore(tmp_path / "latents", memory=False), **latent_kwargs
    )
    assert latents_warm.cache_status == "reused"
    assert latents_disk.cache_status == "reused"
    assert len(raw_latents) == 1
    _assert_cache_equal(latents_cold, latents_warm)
    _assert_cache_equal(latents_cold, latents_disk)

    rollout_store = ArtifactStore(tmp_path / "rollouts")
    rollout_kwargs = dict(
        model=model,
        model_identity=rollout_model_identity,
        dataset=rollout_data,
        spec=rollout_spec,
        split="test",
        limit=None,
        seed=_SEED,
        max_horizon=_MAX_HORIZON,
        device=device,
        selected_windows=rollout_windows,
    )
    rollouts_cold = produce_rollouts(store=rollout_store, **rollout_kwargs)
    assert rollouts_cold.cache_status == "computed"
    assert (
        rollouts_cold.meta["inputs"]["model"]["action_scaler"]
        == (rollout_model_identity["action_scaler"])
    )
    print(
        f"native rollouts artifact hash={rollouts_cold.hash}, "
        f"dtype={rollouts_cold.arrays['predicted'].dtype}"
    )
    assert rollouts_cold.meta["inputs"]["selected_windows"] == rollout_windows
    assert [int(i) for i in rollouts_cold.arrays["window_indices"]] == rollout_windows
    reference_eval = np.load(run_dir / _EVAL_ARRAYS_RELPATH)
    assert [int(e) for e in rollouts_cold.arrays["window_episodes"]] == [
        int(e) for e in reference_eval["rollout_episodes"][:_ROLLOUT_N_WINDOWS]
    ]
    max_error = 0.0
    predicted = rollouts_cold.arrays["predicted"]
    real = rollouts_cold.arrays["real"]
    copy_last = rollouts_cold.arrays["copy_last"]
    for horizon in range(1, _MAX_HORIZON + 1):
        pred_error = float(
            np.abs(
                ((predicted[:, horizon - 1] - real[:, horizon - 1]) ** 2).mean(axis=-1)
                - reference_eval[f"rollout_error_real_h{horizon}"][:_ROLLOUT_N_WINDOWS]
            ).max()
        )
        copy_error = float(
            np.abs(
                ((copy_last - real[:, horizon - 1]) ** 2).mean(axis=-1)
                - reference_eval[f"rollout_error_copy_last_h{horizon}"][:_ROLLOUT_N_WINDOWS]
            ).max()
        )
        print(f"native rollouts h={horizon}: predicted={pred_error:.3e} copy_last={copy_error:.3e}")
        max_error = max(max_error, pred_error, copy_error)
    assert max_error <= _MAX_ABS_ERROR

    rollouts_warm = produce_rollouts(store=rollout_store, **rollout_kwargs)
    rollouts_disk = produce_rollouts(
        store=ArtifactStore(tmp_path / "rollouts", memory=False), **rollout_kwargs
    )
    assert rollouts_warm.cache_status == "reused"
    assert rollouts_disk.cache_status == "reused"
    _assert_cache_equal(rollouts_cold, rollouts_warm)
    _assert_cache_equal(rollouts_cold, rollouts_disk)
