"""E2E tests for benchmark-sourced runs (`add-benchmarks` design.md decision 6, task 4.2;
`specs/benchmark-contract/spec.md` "Benchmark runs need no dataset or environment",
"Uncertainty clustered by benchmark group").

Task 4.2's own red phase: `resolve.py`'s benchmark dispatch (`produce_benchmark_activations`
for a `source`-bearing `activations` alias, `benchmark_adapter`/`frames` for a `head` alias
with `benchmark: external`), the dataset-free resolution in `run.py`
(`run_instrument`/`_prepare_suite`/`_study_cell_spec`), and the null-interval-with-a-reason
branch of `heads/benchmark/measure.py` do not exist yet when this file is written, so every
test below fails until they are implemented.

`test_dataset_free_benchmark_readout_run` is the scenario "Dataset-free readout run": it
writes the synthetic `above` benchmark to `tmp_path`, sets `WMDX_BENCHMARKS`, and runs
`heads/benchmark` through `run_resolved` on `synthetic:layered` at
`encoder.blocks.1.resid_post`, `tokens: cls`, `kind: linear`, `benchmark: external`, naming no
`dataset` and no `env` -- the sizing (`n_groups=600`, `clips_per_group=4`, `clip_lengths=(6,)`,
`frames=1`) matches `tests/core/test_heads.py`'s own `_EXTERNAL_*` constants, whose known
answer at this configuration is 0.986 accuracy, well past the 0.95 threshold this test checks.
It also renders the run's report (`worldmodel_dx.report.render`) as its own verifiable,
repeatable artifact.

`test_window_alias_without_a_dataset_fails_at_preflight_naming_the_alias` is the scenario
"Window alias without a dataset": a run mixing a benchmark-sourced `activations` alias with a
`latents` alias (which always needs dataset windows) and naming no dataset fails at preflight,
before any model or dataset loads, naming the alias that needs one.

`test_one_test_group_yields_a_null_interval_with_a_reason` is the scenario "One test group" of
"Uncertainty clustered by benchmark group": a benchmark whose test split holds exactly one
group (three groups total, a 70/30 split rounds to two train groups and one test group) still
reports the score, but its interval is null and the result states the reason.

Task 5.1 adds three more scenarios, over the new `configs/benchmark/synthetic.yaml`,
`configs/suite/benchmark_readout.yaml` and `configs/study/benchmark_readout.yaml`: composing
`benchmark=synthetic` into `params.source`/`params.head.benchmark` through Hydra
(`test_benchmark_group_composes_source_and_head`), a study run of the readout suite over two
seeds producing two indexed cells with distinct head artifact ids
(`test_benchmark_readout_study_produces_two_cells_with_distinct_heads`), and the same study
demanding no env (`test_benchmark_readout_study_needs_no_env`, checked by asserting neither
child run's config names one). These fail until the three config files exist, so this is
task 5.1's own red phase for the config-composition failure modes ("`benchmark=synthetic`
does not compose", "the study over the readout suite demands an env", "two study cells reuse
each other's head artifacts across models").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from hydra import compose, initialize_config_dir

from worldmodel_dx.benchmarks.synthetic import SyntheticBenchmarkAdapter, write_synthetic_benchmark
from worldmodel_dx.core.artifacts.heads import produce_head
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
from worldmodel_dx.core.runner.resolve import resolve_model
from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.index import find_run, query_runs
from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.instruments.heads.benchmark.measure import measure
from worldmodel_dx.report import render
from worldmodel_dx.synthetic.data import SyntheticDataset

_MODEL_REF = "synthetic:layered"
_DEVICE = "cpu"

#: The known-answer sizing `tests/core/test_heads.py`'s own `_EXTERNAL_*` constants use for
#: the `above` label: at `frames=1`, `encoder.blocks.1.resid_post`, `tokens: cls`, a linear
#: head reaches 0.986 accuracy (task 3.1's own progress note).
_KNOWN_ANSWER_N_GROUPS = 600
_KNOWN_ANSWER_CLIPS_PER_GROUP = 4
_KNOWN_ANSWER_CLIP_LENGTHS = (6,)
_KNOWN_ANSWER_FRAMES = 1
_KNOWN_ANSWER_SEED = 0


def _write_benchmark(tmp_path: Path, name: str, **overrides: Any) -> Path:
    """A `WMDX_BENCHMARKS` root holding one synthetic benchmark under `name`; returns the
    root (not the benchmark directory itself), the shape `os.environ["WMDX_BENCHMARKS"]`
    needs."""
    root = tmp_path / "benchmarks_root"
    params: dict[str, Any] = {
        "label": "above",
        "n_groups": _KNOWN_ANSWER_N_GROUPS,
        "clips_per_group": _KNOWN_ANSWER_CLIPS_PER_GROUP,
        "clip_lengths": _KNOWN_ANSWER_CLIP_LENGTHS,
        "seed": _KNOWN_ANSWER_SEED,
    }
    params.update(overrides)
    write_synthetic_benchmark(root / name, **params)
    return root


def _write_instrument(root: Path, name: str, *, artifacts: str, measure_source: str) -> str:
    """A minimal self-contained instrument, the same shape
    `tests/core/test_runner_preflight.py::_write_instrument` already uses."""
    instrument_dir = root / "e2e" / name
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(
        f"artifacts:\n{artifacts}"
        "model_methods: []\nlabels: false\nsimulator: false\n"
        "cost: 1\ndescriptive: true\n"
    )
    (instrument_dir / "measure.py").write_text(measure_source)
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return f"e2e/{name}"


def _clip_group(adapter: SyntheticBenchmarkAdapter, clip_id: str) -> int:
    return adapter._index[clip_id]["group"]  # noqa: SLF001 -- test-only introspection


def _composition(dataset: SyntheticDataset) -> tuple[CombinedDataset, CompositionSpec]:
    """The same one-source composition pattern `tests/core/test_heads.py::_composition` uses
    -- `dataset`/`spec` are accepted by `produce_head` but unused on the `external` path."""
    source = SyntheticSource(dataset, dataset_uid="A", name="A")
    manifest = DatasetManifest(
        dataset_id="A",
        content_hash="sha256:0",
        dataset_uid="A",
        n_episodes=len(source.lengths),
        split_salt="test-benchmarks-e2e-salt",
        created="2026-06-10T00:00:00+00:00",
    )
    selection = parse_selection("all", manifest.n_episodes, manifest=manifest)
    combined = CombinedDataset([LoadedSource(source, manifest, selection)])
    spec = CompositionSpec(sources=[SourceSpec("A", "all")])
    return combined, spec


# == Requirement: "Benchmark runs need no dataset or environment" ==============================


def test_dataset_free_benchmark_readout_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario "Dataset-free readout run": `heads/benchmark` completes and indexes a run
    whose `metrics.json` holds the head's score and its control, naming no `dataset` and no
    `env`."""
    benchmarks_root = _write_benchmark(tmp_path, "synthetic")
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))

    spec = parse_run(
        {
            "kind": "instrument",
            "name": "benchmark_readout_dataset_free",
            "why": "task 4.2: a dataset-free benchmark readout run through the runner",
            "instrument": "heads/benchmark",
            "model": _MODEL_REF,
            "params": {
                "head": {
                    "site": "encoder.blocks.1.resid_post",
                    "tokens": "cls",
                    "kind": "linear",
                    "benchmark": "external",
                },
                "source": {"benchmark": "synthetic", "frames": _KNOWN_ANSWER_FRAMES},
                "task": "classification",
            },
        }
    )

    record = run_resolved(spec, outputs_root=tmp_path)
    all_metrics = load_metrics(record.run_id, outputs_root=tmp_path)
    metrics = all_metrics["heads/benchmark"]

    assert "skipped" not in metrics
    assert metrics["task"] == "classification"
    assert metrics["score"] >= 0.95
    ci_low, ci_high = metrics["control_score_ci"]
    assert ci_low <= 0.5 <= ci_high, (
        f"chance (0.5) must fall inside the control's bootstrap interval [{ci_low}, {ci_high}]"
    )

    indexed = find_run(tmp_path, record.run_id)
    assert indexed is not None
    assert Path(indexed.run_dir).exists()

    report_text = render(record.run_id, outputs_root=tmp_path)
    assert "heads/benchmark" in report_text
    assert "skipped" not in report_text


def test_window_alias_without_a_dataset_fails_at_preflight_naming_the_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario "Window alias without a dataset": a run mixing a benchmark-sourced
    `activations` alias with a `latents` alias (which always needs dataset windows), and
    naming no dataset, fails at preflight -- before any model or dataset loads -- naming the
    alias that needs a dataset."""
    benchmarks_root = _write_benchmark(tmp_path, "synthetic")
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    instruments_root = tmp_path / "instruments"
    instrument_key = _write_instrument(
        instruments_root,
        "mixed_alias",
        artifacts=("  acts: {artifact: activations}\n  lat: {artifact: latents}\n"),
        measure_source="def measure(**kwargs):\n    return {'ok': True}\n",
    )
    spec = parse_run(
        {
            "kind": "instrument",
            "name": "mixed_alias_without_dataset",
            "why": "a window alias without a dataset must fail at preflight, naming the alias",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "source": {"benchmark": "synthetic"},
            },
        }
    )
    calls = {"model": 0, "data": 0}

    import worldmodel_dx.core.runner.run as run_module

    def resolve_model_spy(*args: Any, **kwargs: Any) -> Any:
        calls["model"] += 1
        raise AssertionError("preflight failure must precede model loading")

    def resolve_data_spy(*args: Any, **kwargs: Any) -> Any:
        calls["data"] += 1
        raise AssertionError("preflight failure must precede dataset loading")

    monkeypatch.setattr(run_module, "resolve_model", resolve_model_spy)
    monkeypatch.setattr(run_module, "resolve_data", resolve_data_spy)

    with pytest.raises(ValueError, match="lat"):
        run_resolved(spec, outputs_root=tmp_path, instruments_root=instruments_root)

    assert calls == {"model": 0, "data": 0}
    assert not (tmp_path / "artifacts").exists()


# == Requirement: "Uncertainty clustered by benchmark group" ===================================


def test_one_test_group_yields_a_null_interval_with_a_reason(
    synthetic_dataset: SyntheticDataset, tmp_path: Path
) -> None:
    """Scenario "One test group": a benchmark whose test split holds exactly one group (three
    groups total, a 70/30 split rounds to two train groups -- enough for `produce_head`'s own
    fit/validation split -- and one test group) still reports the score, but its interval is
    null and the result states that fewer than two groups are available."""
    root = tmp_path / "one_group_benchmark"
    write_synthetic_benchmark(
        root, label="above", n_groups=3, clips_per_group=4, clip_lengths=(6,), seed=0
    )
    adapter = SyntheticBenchmarkAdapter(root)
    test_groups = {_clip_group(adapter, clip_id) for clip_id in adapter.clip_ids("test")}
    assert len(test_groups) == 1, "fixture must produce exactly one test group"

    model, identity, _scaler = resolve_model(_MODEL_REF, outputs_root=tmp_path / "model")
    combined, spec = _composition(synthetic_dataset)
    store = ArtifactStore(tmp_path / "store")

    head = produce_head(
        store=store,
        model=model,
        model_identity=identity,
        dataset=combined,
        spec=spec,
        limit=None,
        seed=0,
        device=_DEVICE,
        site="encoder.blocks.1.resid_post",
        benchmark="external",
        kind="linear",
        tokens="cls",
        benchmark_adapter=adapter,
        frames=1,
    )

    result = measure(
        head_test_pred=head.arrays["test_pred"],
        head_test_target=head.arrays["test_target"],
        head_test_clusters=head.arrays["test_clusters"],
        task="classification",
        n_resamples=200,
    )

    assert result["score"] is not None
    assert result["score_ci"] is None
    assert result.get("score_ci_reason") == "fewer than two groups are available"


# == Requirement: task 5.1 "Configs" ============================================================

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"


def test_benchmark_group_composes_source_and_head() -> None:
    """Failure mode "the group does not compose": selecting `benchmark=synthetic` through
    Hydra sets `params.source.benchmark` and `params.head.benchmark`, leaving `head.positions`
    untouched (design decision 9: "`head.positions` stays a run choice")."""
    with initialize_config_dir(config_dir=str(_CONFIGS_DIR), version_base=None):
        cfg = compose(config_name="run", overrides=["benchmark=synthetic", "why=test"])
    assert cfg.params.source.benchmark == "synthetic"
    assert cfg.params.head.benchmark == "external"
    assert "positions" not in cfg.params.head


def _run_benchmark_readout_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[Any]]:
    """Write the synthetic benchmark to `tmp_path`, point `WMDX_BENCHMARKS` at it, and run
    `configs/study/benchmark_readout.yaml` (loaded as plain YAML, the same way `_resolve_
    study_suite` reads a suite file -- neither goes through Hydra). Returns the outputs root
    and the study's two indexed child (suite) records, found by `inputs_contain` on the
    parent's run id (`tests/core/test_study_execution.py`'s own pattern -- a `RunRecord` has
    no `name` field to filter on directly)."""
    benchmarks_root = _write_benchmark(tmp_path, "synthetic")
    monkeypatch.setenv("WMDX_BENCHMARKS", str(benchmarks_root))
    study_payload = yaml.safe_load((_CONFIGS_DIR / "study" / "benchmark_readout.yaml").read_text())
    outputs_root = tmp_path / "outputs"
    parent = run_resolved(parse_run(study_payload), outputs_root=outputs_root)
    children = query_runs(outputs_root, kind=RunKind.SUITE, inputs_contain=f"run:{parent.run_id}")
    return outputs_root, children


def test_benchmark_readout_study_produces_two_cells_with_distinct_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure mode "two study cells reuse each other's head artifacts across models": a
    study run of `configs/study/benchmark_readout.yaml` over `synthetic:layered` with seeds 0
    and 1 produces two indexed cells, each training its own head artifact (a different fit/
    validation split per seed, `core/artifacts/heads.py::_split_fit_val`).

    Each cell calls `produce_head` twice -- once for the `head` alias and once for `control`
    (`src/worldmodel_dx/instruments/heads/benchmark/requires.yaml`'s own two aliases, the
    latter with `label_shuffle_seed: 0`) -- so the spy records both and this test isolates the
    `head` alias's own calls (`label_shuffle_seed is None`, the only distinguisher available
    from the producer's own keyword arguments) to check the failure mode this task names."""
    import functools

    import worldmodel_dx.core.artifacts.head as head_module

    original_produce_head = head_module.produce_head
    head_alias_hashes: list[str] = []

    @functools.wraps(original_produce_head)
    def _spy_produce_head(*args: Any, **kwargs: Any) -> Any:
        # `functools.wraps` keeps the spy's `inspect.signature` identical to the real
        # `produce_head` -- `resolve.py::_producer_kwargs` inspects the producer's own
        # signature to decide which common arguments (e.g. `split`, which `produce_head` does
        # not accept) to forward; a bare `*args, **kwargs` spy would look like it accepts
        # every keyword and silently change what gets called.
        artifact = original_produce_head(*args, **kwargs)
        if kwargs.get("label_shuffle_seed") is None:
            head_alias_hashes.append(artifact.hash)
        return artifact

    monkeypatch.setattr(head_module, "produce_head", _spy_produce_head)

    _outputs_root, children = _run_benchmark_readout_study(tmp_path, monkeypatch)

    assert len(children) == 2
    assert [child.seed for child in sorted(children, key=lambda c: c.seed)] == [0, 1]

    assert len(head_alias_hashes) == 2
    assert len(set(head_alias_hashes)) == 2, "each study cell must train its own head artifact"


def test_benchmark_readout_study_needs_no_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure mode "the study over the readout suite demands an env": every child run of
    `configs/study/benchmark_readout.yaml` completes and is indexed without an `env` in its
    resolved config (design decision 6: "Dataset-free resolution")."""
    outputs_root, children = _run_benchmark_readout_study(tmp_path, monkeypatch)

    assert len(children) == 2
    for child in children:
        assert Path(child.run_dir).exists()
        child_config = yaml.safe_load((Path(child.run_dir) / "config.yaml").read_text())
        assert child_config.get("env") is None
        assert child_config.get("dataset") is None
        metrics = load_metrics(child.run_id, outputs_root=outputs_root)
        assert "skipped" not in metrics["heads/benchmark"]
