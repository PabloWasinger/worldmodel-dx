"""End-to-end test for `add-backbone-adapter` task 6.1 (`specs/backbone-adapter/spec.md`,
"Encode-stage instruments run on a backbone end to end"): a backbone reference must run
through `run_resolved`, on the `synthetic` dataset, exactly the way `run:<id>` (LeWM) and
`synthetic:<preset>` models already do (`tests/instruments/test_interventions_e2e.py`,
`tests/instruments/probing/test_runner_integration.py`).

Two failure modes (tasks.md 6.1's own list):

1. `heads/benchmark` cannot resolve backbone sites through the runner (`probing/layerwise`'s
   own retired curve, `unify-probes` proposal) -- guarded by
   `test_head_probe_runs_on_a_backbone_through_the_runner` below: `random:0@backbone:
   vit_tiny`'s own `encoder.blocks.0.resid_post` and `encoder.blocks.1.resid_post` sites are
   requested by name, the run must not be skipped, and it must leave an indexed
   `metrics.json`.
2. Random-encoder pairs for a backbone primary are not produced or not cited as inputs --
   guarded by `test_static_probe_random_encoder_pairs_for_a_backbone_primary` below: `probing/
   static_probe` on `backbone:vit_tiny` (local weights written by `save_pretrained` into
   `tmp_path`, recipe in a temporary `WMDX_CONFIGS_ROOT`) with seeds 0, 1 and 2 must not be
   skipped, and the three auxiliary artifact hashes it produces (spec.md "Random-encoder
   pairs for a backbone primary": `random:<seed>@backbone:<name>` for each seed) must be
   cited among the run's own inputs.

Both scenarios use the runner's own default `Budget` (each instrument's own `requires.yaml`
already pins `limit: 20000`, above the ceiling `_producer_kwargs` enforces against a smaller
budget's `n_windows` -- `core/runner/resolve.py`): the `synthetic` dataset itself has far
fewer than 20000 windows (64 episodes of 72 steps, `resolve.py::_SYNTHETIC_DATASET_N_EPISODES`),
so the actual window count stays small even though the requested ceiling does not, and the
backbone's own forward pass (real `transformers` compute, not the free numpy synthetic model)
stays fast on a `vit_tiny` recipe (2 blocks, hidden size 32, patch 8).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from worldmodel_dx.core.runner.run import METRICS_FILENAME, load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.records import RunKind

_BACKBONE = "vit_tiny"
_DATASET = "synthetic"
_BLOCK0 = "encoder.blocks.0.resid_post"
_BLOCK1 = "encoder.blocks.1.resid_post"

_RECIPE = {
    "name": _BACKBONE,
    "architecture": {
        "skeleton": "hf_vit",
        "config": {
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "image_size": 32,
            "patch_size": 8,
            "num_channels": 3,
        },
    },
    "tokens": {"prefix": 1, "cls": True},
    "input": {"size": 32, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
    "encode": {"pool": "cls"},
}


def _write_recipe(configs_root: Path, raw: dict) -> None:
    import yaml

    backbone_dir = configs_root / "backbone"
    backbone_dir.mkdir(parents=True, exist_ok=True)
    (backbone_dir / f"{_BACKBONE}.yaml").write_text(yaml.safe_dump(raw))


def test_head_probe_runs_on_a_backbone_through_the_runner(tmp_path: Path) -> None:
    """spec.md "Layerwise probing on the tiny backbone": `heads/benchmark` (`probing/
    layerwise`'s own retired curve, `unify-probes` proposal) on `random:0@backbone:vit_tiny`,
    over the `synthetic` dataset, at both of the backbone's own block sites -- the run is not
    skipped and its index record lists the model reference among its inputs (spec.md's own
    scenario)."""
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "backbone_e2e_head",
            "why": (
                "add-backbone-adapter tasks.md 6.1 / unify-probes tasks.md 4.1: head probing "
                "on a backbone end to end, replacing probing/layerwise"
            ),
            "instrument": "heads/benchmark",
            "model": f"random:0@backbone:{_BACKBONE}",
            "dataset": _DATASET,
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
    assert any(f"random:0@backbone:{_BACKBONE}" in value for value in record.inputs), (
        f"model reference missing from run inputs: {record.inputs!r}"
    )

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["heads/benchmark"]
    assert "skipped" not in entry, f"heads/benchmark was skipped: {entry.get('skipped')!r}"
    assert set(entry) >= {_BLOCK0, _BLOCK1}

    on_disk = json.loads((Path(record.run_dir) / METRICS_FILENAME).read_text())
    assert on_disk["heads/benchmark"][_BLOCK0]["score"] == (entry[_BLOCK0]["score"])


def test_static_probe_random_encoder_pairs_for_a_backbone_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """spec.md "Random-encoder pairs for a backbone primary": `probing/static_probe` on
    `backbone:vit_tiny`, with local weights and seeds 0, 1, 2, expands each auxiliary to
    `random:<seed>@backbone:vit_tiny` and cites the three auxiliary artifact hashes among the
    run's own inputs -- the second failure mode this file guards."""
    from transformers import ViTConfig, ViTModel

    configs_root = tmp_path / "configs"
    monkeypatch.setenv("WMDX_CONFIGS_ROOT", str(configs_root))

    torch.manual_seed(0)
    weights_model = ViTModel(
        ViTConfig(**_RECIPE["architecture"]["config"]), add_pooling_layer=False
    )
    weights_dir = tmp_path / "weights"
    weights_model.save_pretrained(weights_dir)
    _write_recipe(configs_root, {**_RECIPE, "weights": {"local": str(weights_dir)}})

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "backbone_e2e_static_probe",
            "why": "add-backbone-adapter tasks.md 6.1: random-encoder pairs for a backbone primary",
            "instrument": "probing/static_probe",
            "model": f"backbone:{_BACKBONE}",
            "dataset": _DATASET,
            "params": {
                "alpha": 1.0,
                "scale_targets": False,
                "mlp_hidden": [8],
                "mlp_max_iter": 50,
                "seed": 0,
                "n_bootstrap_resamples": 5,
                "artifact_sets": {
                    "random_encoder_features": [
                        [
                            {"model": f"random:{seed}@primary", "alias": alias, "split": alias}
                            for alias in ("train", "test")
                        ]
                        for seed in (0, 1, 2)
                    ]
                },
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)
    assert record.kind == RunKind.INSTRUMENT

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    entry = metrics["probing/static_probe"]
    assert "skipped" not in entry, f"static_probe was skipped: {entry.get('skipped')!r}"
    assert "state" in entry

    auxiliary_hashes = {
        value.removeprefix("artifact:") for value in record.inputs if value.startswith("artifact:")
    }
    # Six auxiliary artifacts (train + test per seed) plus the two primary aliases, at least.
    assert len(auxiliary_hashes) >= 8

    # `run.py::_produce_auxiliary_features` records each pair's expansion under
    # `execution.realized.artifacts.auxiliary.random_encoder_features` for a bare `kind:
    # instrument` run (`tests/instruments/probing/test_runner_integration.py::
    # test_three_native_auxiliary_pairs_reuse_cache_and_follow_effective_window_cap`'s own
    # pattern, one level shallower here since that test's own suite run nests one level
    # deeper under the instrument's own key) -- spec.md "Random-encoder pairs for a backbone
    # primary" names the expanded reference form directly, so this checks it there rather
    # than by substring on the plain `record.inputs` hash list (which never carries the model
    # reference string itself).
    import yaml

    execution = yaml.safe_load((Path(record.run_dir) / "config.yaml").read_text())["execution"]
    pairs = execution["realized"]["artifacts"]["auxiliary"]["random_encoder_features"]
    assert [pair["seed"] for pair in pairs] == [0, 1, 2]
    for seed, pair in zip((0, 1, 2), pairs, strict=True):
        for member in pair["members"]:
            assert member["expanded_reference"] == f"random:{seed}@backbone:{_BACKBONE}"
            assert f"artifact:{member['auxiliary_artifact_hash']}" in record.inputs
