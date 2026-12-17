"""Tests for the per-kind resolved-YAML schema (design "Contracts": schema.py; decisions
2, 3, 4; spec.md "Validation before compute", "Metric addresses", "Interp suite schema",
"Single budget").

`parse_run` takes a plain mapping -- the shape a resolved YAML becomes after
`yaml.safe_load` -- and dispatches on `kind`; nothing here goes through Hydra or a file on
disk (design decision 1). Fixtures reference the repository's own synthetic world
(`synthetic:<preset>` / `dataset: synthetic`) rather than a trained run, so a later task can
actually resolve these mappings without GPU or real data.

`Budget`, `MetricAddress` and every `*Run` class already exist as skeletons from task 1.1
with `raise NotImplementedError` bodies (`Budget` has no defaults, no `from_yaml`;
`MetricAddress.parse`/`__str__` and `parse_run` are unimplemented) -- every test below fails
against that skeleton, the "fails on import" task 2.1 asks for before `schema.py` is filled
in by task 2.2 (in practice most fail at call time with `NotImplementedError`, one
(`test_budget_defaults_equal_the_four_documented_values`) at collection time, since
`Budget()` with no arguments is invalid against required fields with no defaults -- the same
pattern `test_runs.py`'s `_VALID_SPEC` and `_record`'s `kind=RunKind.ARTIFACT` default use).

The interp suite fixture below is Appendix A.1 of `docs/design/2026-09-07-scope.md`
(`suites/interp/equivariance_so2.yaml`), trimmed to the fields design.md's Contracts section
actually names for `InterpSuiteRun` and with its instrument names replaced by the one dummy
instrument this change ships (spec.md "Interp suite schema" / scenario "Appendix suite
validates": "the suite of Appendix A ... parsed with its instrument names replaced by
dummies").
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from worldmodel_dx.core.runner.schema import (
    ArtifactRun,
    Budget,
    InstrumentRun,
    InterpSuiteRun,
    MetricAddress,
    StudyRun,
    parse_run,
)
from worldmodel_dx.core.runs.records import RunKind

# Fixture references (module docstring): a preset and the literal `synthetic` dataset, never
# a trained run -- schema validation never touches disk or a model.
_SYNTHETIC_MODEL = "synthetic:perfect"
_SYNTHETIC_DATA = "synthetic"
_DUMMY_INSTRUMENT = "dummy/latent_norm"


# ---------------------------------------------------------------------------
# Valid mappings of the four kinds (design.md "Contracts": RunKind minus `train`)
# ---------------------------------------------------------------------------


def _valid_artifact_mapping() -> dict[str, Any]:
    return {
        "kind": "artifact",
        "name": "latents_on_synthetic",
        "why": "canonical latents for the dummy suite fixture",
        "artifact": "latents",
        "model": _SYNTHETIC_MODEL,
        "dataset": _SYNTHETIC_DATA,
        "split": "test",
    }


def _valid_instrument_mapping() -> dict[str, Any]:
    return {
        "kind": "instrument",
        "name": "dummy_latent_norm_on_synthetic",
        "why": "known-answer check of the dummy instrument on the fixture",
        "instrument": _DUMMY_INSTRUMENT,
        "model": _SYNTHETIC_MODEL,
        "dataset": _SYNTHETIC_DATA,
        "split": "test",
    }


def _valid_interp_suite_mapping() -> dict[str, Any]:
    """Appendix A.1's `equivariance_so2` interp suite (module docstring), instrument names
    replaced by `dummy/latent_norm` and trimmed to `InterpSuiteRun`'s named fields
    (`hypothesis`, `predictions`, `instruments`, `external_criterion`, `verdict`,
    `promotion_candidates`); `instruments` keeps the appendix's own shape, a list of
    single-key mappings from instrument name to its params, since only the names change."""
    return {
        "kind": "suite",
        "name": "interp/equivariance_so2",
        "why": "first hypothesis of the equivariance line; base for forcing it in the loss",
        "hypothesis": (
            "A LeWM trained on canonical PushT acquires approximate SO(2) equivariance in "
            "the encoder, but the predictor's transition does not, and that gap explains "
            "the zero-shot planning failure on rotated scenes."
        ),
        "predictions": {
            "P1": "mean_norm(trained encoder) < 0.5 * mean_norm(random encoder)",
        },
        "instruments": [
            {_DUMMY_INSTRUMENT: {"controls": ["shuffled_dims"]}},
        ],
        "external_criterion": _DUMMY_INSTRUMENT,
        "verdict": {
            "confirmed": "P1 holds in at least 2 of 3 seeds",
            "refuted": "P1 fails: no equivariance beyond the random encoder",
        },
        "promotion_candidates": [f"{_DUMMY_INSTRUMENT}.mean_norm@source=synthetic"],
    }


def _valid_study_mapping() -> dict[str, Any]:
    return {
        "kind": "study",
        "name": "dummy_preset_sweep",
        "why": "compare two synthetic presets on the dummy interp suite",
        "models": ["synthetic:perfect", "synthetic:noisy"],
        "envs": ["synthetic"],
        "seeds": [0],
        "suites": ["interp/equivariance_so2"],
    }


def test_parse_run_accepts_a_valid_artifact_mapping() -> None:
    parsed = parse_run(_valid_artifact_mapping())

    assert isinstance(parsed, ArtifactRun)
    assert parsed.kind == RunKind.ARTIFACT
    assert parsed.why == "canonical latents for the dummy suite fixture"


def test_runner_kinds_have_typed_mode_and_budget_fields() -> None:
    mapping = _valid_artifact_mapping()
    mapping.update(
        {
            "mode": "logs",
            "budget": {
                "n_windows": 7,
                "n_episodes": 3,
                "horizons": [1, 4],
                "seeds": 2,
            },
        }
    )

    parsed = parse_run(mapping)

    assert isinstance(parsed, ArtifactRun)
    assert parsed.mode == "logs"
    assert parsed.budget.n_windows == 7
    assert parsed.budget.n_episodes == 3
    assert parsed.budget.horizons == [1, 4]
    assert parsed.budget.seeds == 2


def test_parse_run_accepts_a_valid_instrument_mapping() -> None:
    parsed = parse_run(_valid_instrument_mapping())

    assert isinstance(parsed, InstrumentRun)
    assert parsed.kind == RunKind.INSTRUMENT
    assert parsed.why == "known-answer check of the dummy instrument on the fixture"


def test_parse_run_accepts_a_valid_interp_suite_mapping() -> None:
    """Spec.md "Interp suite schema" / scenario "Appendix suite validates": the trimmed
    Appendix A suite validates and its promotion candidates parse as metric addresses."""
    parsed = parse_run(_valid_interp_suite_mapping())

    assert isinstance(parsed, InterpSuiteRun)
    assert parsed.kind == RunKind.SUITE
    assert parsed.hypothesis
    assert parsed.predictions == {
        "P1": "mean_norm(trained encoder) < 0.5 * mean_norm(random encoder)"
    }
    assert parsed.external_criterion == _DUMMY_INSTRUMENT
    for candidate in parsed.promotion_candidates:
        address = MetricAddress.parse(str(candidate))
        assert address.family == "dummy"
        assert address.name == "latent_norm"


def test_parse_run_accepts_a_valid_study_mapping() -> None:
    parsed = parse_run(_valid_study_mapping())

    assert isinstance(parsed, StudyRun)
    assert parsed.kind == RunKind.STUDY
    assert parsed.models == ["synthetic:perfect", "synthetic:noisy"]
    assert parsed.envs == ["synthetic"]
    assert parsed.seeds == [0]
    assert parsed.suites == ["interp/equivariance_so2"]


@pytest.mark.parametrize(
    "members",
    [
        None,
        {},
        [],
        [{"dummy/latent_norm": {}, "other/instrument": {}}],
        [{"": {}}],
        [{"dummy/latent_norm": []}],
        [{"dummy/latent_norm": {}}, {"dummy/latent_norm": {}}],
    ],
)
def test_eval_suite_rejects_empty_ambiguous_or_malformed_member_shapes(
    members: Any,
) -> None:
    """Eval suites use the same exact one-name member shape as interpretation suites."""
    mapping = {
        "kind": "suite",
        "name": "eval/strict-shape",
        "why": "malformed eval suite declarations must fail before loading",
        "params": {"instruments": members},
    }

    with pytest.raises(ValueError, match="instrument|member|mapping|duplicate|list"):
        parse_run(mapping)


# ---------------------------------------------------------------------------
# Rejections: spec.md "Validation before compute" / scenario "Invalid YAML fails early"
# ---------------------------------------------------------------------------


def test_parse_run_rejects_a_mapping_missing_why() -> None:
    mapping = _valid_artifact_mapping()
    del mapping["why"]

    with pytest.raises(ValueError, match="why"):
        parse_run(mapping)


def test_parse_run_rejects_an_unknown_kind() -> None:
    mapping = _valid_artifact_mapping()
    mapping["kind"] = "bogus"

    with pytest.raises(ValueError, match=r"(?i)kind"):
        parse_run(mapping)


def test_parse_run_rejects_a_malformed_promotion_candidate_address() -> None:
    """ "malformed address": a promotion candidate that does not match
    `<family>/<name>.<metric>[@<param>=<value>]` (spec.md "Metric addresses")."""
    mapping = _valid_interp_suite_mapping()
    mapping["promotion_candidates"] = ["dummy_latent_norm.mean_norm"]  # missing the `/`

    with pytest.raises(ValueError, match="promotion_candidates"):
        parse_run(mapping)


def test_parse_run_rejects_a_promotion_candidate_outside_the_suite() -> None:
    """A syntactically valid address naming an instrument the suite never lists (design
    decision 3: "promotion candidates ... validated at parse time against the suite's
    instruments")."""
    mapping = _valid_interp_suite_mapping()
    mapping["promotion_candidates"] = ["other/instrument.mean_norm@source=synthetic"]

    with pytest.raises(ValueError, match="promotion_candidates"):
        parse_run(mapping)


def test_parse_run_rejects_an_interp_suite_without_predictions_and_without_exploratory() -> None:
    """Spec.md "Interp suite schema": "a suite without predictions declares
    `exploratory: true`" -- missing both is rejected."""
    mapping = _valid_interp_suite_mapping()
    del mapping["predictions"]
    assert "exploratory" not in mapping

    with pytest.raises(ValueError, match=r"(?i)predictions|exploratory"):
        parse_run(mapping)


def test_parse_run_accepts_an_exploratory_interp_suite_without_predictions() -> None:
    """The escape hatch of the same requirement: `exploratory: true` makes a suite without
    `predictions` valid (design decision 4)."""
    mapping = _valid_interp_suite_mapping()
    del mapping["predictions"]
    mapping["exploratory"] = True

    parsed = parse_run(mapping)

    assert isinstance(parsed, InterpSuiteRun)
    assert parsed.exploratory is True


# ---------------------------------------------------------------------------
# MetricAddress: spec.md "Metric addresses" / scenario "Address round trip"
# ---------------------------------------------------------------------------


def test_metric_address_round_trip() -> None:
    text = "dummy/latent_norm.mean_norm@source=synthetic"

    address = MetricAddress.parse(text)

    assert address.family == "dummy"
    assert address.name == "latent_norm"
    assert address.metric == "mean_norm"
    assert address.params == {"source": "synthetic"}
    assert str(address) == text


@pytest.mark.parametrize(
    "text",
    [
        "dummy_latent_norm.mean_norm",  # no `/` between family and name
        "dummy/latent_norm",  # no `.metric`
        "dummy/latent_norm.mean_norm@source",  # `@param` with no `=value`
        "dummy/latent_norm.mean_norm@=synthetic",  # `@param` with an empty key
    ],
)
def test_metric_address_parse_rejects_malformed_text(text: str) -> None:
    with pytest.raises(ValueError):
        MetricAddress.parse(text)


@pytest.mark.parametrize(
    "text",
    [
        "dummy/latent_norm.mean_norm@source=synthetic,source=other",
        "dummy/latent_norm.mean_norm@source=",
        "dummy/latent_norm.mean_norm@=synthetic",
    ],
)
def test_metric_address_rejects_duplicate_or_empty_parameters(text: str) -> None:
    """Metric-address parameters are a declaration, so duplicate keys and empty names or
    values must fail before a suite can compute against an ambiguous address."""
    with pytest.raises(ValueError, match=r"(?i)(parameter|empty|duplicate)"):
        MetricAddress.parse(text)


@pytest.mark.parametrize(
    "instruments",
    [
        [{_DUMMY_INSTRUMENT: {}}, {_DUMMY_INSTRUMENT: {}}],
        [{"": {}}],
        [{_DUMMY_INSTRUMENT: {}, "other/instrument": {}}],
    ],
)
def test_interp_suite_rejects_empty_duplicate_or_multi_alias_members(
    instruments: list[dict[str, Any]],
) -> None:
    mapping = _valid_interp_suite_mapping()
    mapping["instruments"] = instruments

    with pytest.raises(ValueError, match=r"(?i)(instrument|alias|name|duplicate)"):
        parse_run(mapping)


# ---------------------------------------------------------------------------
# Budget: design decision 2, spec.md "Single budget"
# ---------------------------------------------------------------------------


def test_budget_defaults_equal_the_four_documented_values() -> None:
    """design.md decision 2 / tasks.md 2.2: `n_windows` 20000, `n_episodes` 100,
    `horizons` [1, 5, 10, 25], `seeds` 1."""
    budget = Budget()

    assert budget.n_windows == 20000
    assert budget.n_episodes == 100
    assert budget.horizons == [1, 5, 10, 25]
    assert budget.seeds == 1


def test_budget_from_yaml_overrides_the_defaults(tmp_path) -> None:
    tier_path = tmp_path / "fast.yaml"
    tier_path.write_text("n_windows: 500\nn_episodes: 10\nhorizons: [1, 5]\nseeds: 3\n")

    budget = Budget.from_yaml(tier_path)

    assert budget.n_windows == 500
    assert budget.n_episodes == 10
    assert budget.horizons == [1, 5]
    assert budget.seeds == 3
    # from_yaml must not mutate the defaults of a plain Budget() built afterward.
    assert Budget().n_windows == 20000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_windows", True),
        ("n_windows", 1.5),
        ("n_windows", "3"),
        ("n_windows", 0),
        ("n_episodes", False),
        ("n_episodes", -1),
        ("seeds", 2.0),
        ("seeds", "2"),
    ],
)
def test_budget_rejects_non_strict_or_non_positive_integer_values(field: str, value: Any) -> None:
    with pytest.raises(ValueError, match=field):
        Budget.model_validate({field: value})


@pytest.mark.parametrize(
    "horizons",
    [[], [1, 1], [2, 1], [0, 1], [1, True], [1, "2"], "1,2"],
)
def test_budget_rejects_malformed_horizons(horizons: Any) -> None:
    with pytest.raises(ValueError, match="horizons"):
        Budget.model_validate({"horizons": horizons})


def test_budget_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="unknown_budget_field"):
        Budget.model_validate({"unknown_budget_field": 1})


def test_valid_mappings_are_not_mutated_by_parse_run() -> None:
    """Guards the fixture builders above against a `parse_run` that mutates its input in
    place, which would make the rejection tests (built by mutating a copy of the same
    builders) unreliable."""
    original = _valid_interp_suite_mapping()
    snapshot = copy.deepcopy(original)

    parse_run(original)

    assert original == snapshot
