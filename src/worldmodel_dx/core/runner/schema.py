"""Per-kind resolved-YAML schema (design "Contracts": schema.py; decisions 2, 3, 4).

`Budget` is the single tier's four knobs, whose defaults live in code (decision 2: the
values a tier YAML overrides through `Budget.from_yaml`, since `configs/tier/` is under a
deny rule no agent lifts); producers receive `limit=n_windows` and `max_horizon=max(horizons)`,
and instruments never see it. `Mode` is `"sim"` or `"logs"`. `ModelRef`, `DataRef` and
`RunRef` name the strings a resolved YAML uses to point at a model, a dataset or another run
-- `resolve.py` parses them, not this module. `MetricAddress` is `<family>/<name>.<metric>`
with optional `@<param>=<value>[,<param>=<value>]` pairs, parsed from a string and resolved
against a run's `metrics.json` (decision 3). `ArtifactRun`, `InstrumentRun`, `EvalSuiteRun`
and `InterpSuiteRun` (`hypothesis`, `predictions`, `instruments`, `external_criterion`,
`verdict`, `promotion_candidates`, `exploratory`) and `StudyRun` (`models`, `envs`, `seeds`,
`suites`, `budget`) each extend `RunSpec` of `core.runs` and keep `why` mandatory.
`parse_run(mapping) -> RunModel` dispatches on `kind` and validates before anything is
loaded (spec.md "Validation before compute"). `EvalSuiteRun` stays a bare envelope: the eval
suite file itself is a non-goal of this change ("no eval suite file yet").
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal, NewType

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from worldmodel_dx.core.runs.records import RunKind
from worldmodel_dx.core.runs.spec import RunSpec

Mode = Literal["sim", "logs"]

#: A model reference: `run:<id>` (a trained run) or `synthetic:<preset>` (design decision 9).
ModelRef = NewType("ModelRef", str)

#: A dataset reference: a dataset uid, or the literal `synthetic`.
DataRef = NewType("DataRef", str)

#: A reference to another run, `run:<id>` -- used by a suite entry's `use:` and by a
#: study's `inputs`.
RunRef = NewType("RunRef", str)

#: Default budget knobs (design decision 2, tasks.md 2.2): `n_windows` limits the windows a
#: producer draws, `n_episodes` the episodes a producer rolls out, `horizons` the rollout
#: lengths a producer evaluates (a producer receives `max(horizons)`), `seeds` the seed
#: sweep width.
_DEFAULT_N_WINDOWS = 20000
_DEFAULT_N_EPISODES = 100
_DEFAULT_HORIZONS = [1, 5, 10, 25]
_DEFAULT_SEEDS = 1


class Budget(BaseModel):
    """The single tier's four knobs (design decision 2; defaults in code, overridable by a
    tier YAML through `from_yaml`): `n_windows` and `max(horizons)` become a producer's
    `limit` and `max_horizon`; `n_episodes` and `seeds` are read by producers that need
    episode counts or a seed sweep. Instruments never receive this object."""

    n_windows: int = _DEFAULT_N_WINDOWS
    n_episodes: int = _DEFAULT_N_EPISODES
    horizons: list[int] = Field(default_factory=lambda: list(_DEFAULT_HORIZONS))
    seeds: int = _DEFAULT_SEEDS

    model_config = ConfigDict(extra="forbid")

    @field_validator("n_windows", "n_episodes", "seeds", mode="before")
    @classmethod
    def _positive_strict_integer(cls, value: Any, info: Any) -> int:
        field_name = info.field_name
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{field_name} must be a positive integer")
        return value

    @field_validator("horizons", mode="before")
    @classmethod
    def _strict_horizons(cls, value: Any) -> list[int]:
        if not isinstance(value, list) or not value:
            raise ValueError("horizons must be a non-empty list of positive integers")
        if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in value):
            raise ValueError("horizons must contain only positive integers")
        if value != sorted(set(value)):
            raise ValueError("horizons must be unique and strictly increasing")
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> Budget:
        """Read a tier YAML at `path` (the same four keys as `Budget`) and build a `Budget`
        that overrides the defaults with whatever it names (design decision 2)."""
        payload = yaml.safe_load(Path(path).read_text()) or {}
        return cls.model_validate(payload)


#: `<family>/<name>.<metric>` with an optional `@<param>=<value>[,<param>=<value>]` suffix
#: (design decision 3).
_METRIC_ADDRESS_RE = re.compile(
    r"^(?P<family>[^/]+)/(?P<name>[^.]+)\.(?P<metric>[^@]+)(?:@(?P<params>.+))?$"
)


class MetricAddress(BaseModel):
    """A parsed `<family>/<name>.<metric>[@<param>=<value>[,<param>=<value>]]` (design
    decision 3): `family`/`name` name an instrument, `metric` a key of its `metrics.json`
    entry, and `params` the `@`-suffix that selects among per-parameter values."""

    family: str
    name: str
    metric: str
    params: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def parse(cls, text: str) -> MetricAddress:
        """Parse `text` into a `MetricAddress`; raises naming the field on a malformed
        address (design decision 3; spec.md "Metric addresses")."""
        match = _METRIC_ADDRESS_RE.match(text)
        if not match:
            raise ValueError(f"malformed metric address: {text!r}")

        params: dict[str, str] = {}
        params_text = match.group("params")
        if params_text:
            for pair in params_text.split(","):
                key, sep, value = pair.partition("=")
                if not sep or not key or not value:
                    raise ValueError(f"malformed metric address parameter {pair!r} in {text!r}")
                if key in params:
                    raise ValueError(f"duplicate metric address parameter {key!r} in {text!r}")
                params[key] = value

        return cls(
            family=match.group("family"),
            name=match.group("name"),
            metric=match.group("metric"),
            params=params,
        )

    def __str__(self) -> str:
        """The canonical string form `parse` inverts (design decision 3, "Address round
        trip")."""
        address = f"{self.family}/{self.name}.{self.metric}"
        if self.params:
            address += "@" + ",".join(f"{key}={value}" for key, value in self.params.items())
        return address


class ExecutionRunSpec(RunSpec):
    """Common typed execution controls shared by every executable run kind."""

    mode: Mode = "sim"
    budget: Budget = Field(default_factory=Budget)


class ArtifactRun(ExecutionRunSpec):
    """An artifact-production run: a producer over a model and a dataset, under the budget
    (design "Contracts": schema.py). `artifact` names the artifact type to produce (e.g.
    `latents`); `model`, `dataset` and `split` come from `RunSpec` and this field."""

    artifact: str | None = None
    split: str | None = None


class InstrumentRun(ExecutionRunSpec):
    """A single instrument run: model, dataset and the instrument's requirements resolved,
    `measure` called with arrays only (design "Contracts": schema.py). `instrument` is the
    `<family>/<name>` the registry discovers (spec.md "Instrument run end to end")."""

    instrument: str | None = None
    split: str | None = None


class EvalSuiteRun(ExecutionRunSpec):
    """A suite of instruments yielding scores for ranking, frozen once promoted. The eval suite file
    itself is a non-goal of this change
    ("no eval suite file yet"); this class stays a bare `RunSpec` envelope until then."""

    @model_validator(mode="after")
    def _instrument_entries_have_strict_shape(self) -> EvalSuiteRun:
        """Validate the bare eval envelope before the runner discovers any instrument."""
        raw = self.params.get("instruments")
        if not isinstance(raw, list) or not raw:
            raise ValueError("eval suite params.instruments must be a non-empty list")
        names: set[str] = set()
        for entry in raw:
            if not isinstance(entry, dict) or len(entry) != 1:
                raise ValueError("each eval suite instrument entry must contain exactly one name")
            name, params = next(iter(entry.items()))
            if not isinstance(name, str) or not name.strip():
                raise ValueError("eval suite instrument names must be non-empty strings")
            if name in names:
                raise ValueError(f"eval suite instrument {name!r} is duplicated")
            if not isinstance(params, dict):
                raise ValueError(f"eval suite instrument {name!r} parameters must be a mapping")
            names.add(name)
        return self


class InterpSuiteRun(ExecutionRunSpec):
    """A suite yielding a verdict on pre-registered predictions: `hypothesis`, `predictions`,
    `instruments`,
    `external_criterion`, `verdict` and `promotion_candidates` are recorded verbatim, never
    judged here; a suite without `predictions` must declare `exploratory: true`.
    `promotion_candidates` are validated at parse time as metric addresses naming one of
    `instruments` (design decision 3)."""

    hypothesis: str
    predictions: dict[str, str] = Field(default_factory=dict)
    instruments: list[dict[str, Any]] = Field(default_factory=list)
    external_criterion: str | None = None
    verdict: dict[str, str] = Field(default_factory=dict)
    promotion_candidates: list[str] = Field(default_factory=list)
    exploratory: bool = False

    @field_validator("promotion_candidates")
    @classmethod
    def _promotion_candidates_are_metric_addresses(cls, value: list[str]) -> list[str]:
        for candidate in value:
            try:
                MetricAddress.parse(candidate)
            except ValueError as exc:
                raise ValueError(
                    f"promotion_candidates: malformed metric address {candidate!r}: {exc}"
                ) from exc
        return value

    @model_validator(mode="after")
    def _instrument_entries_are_single_named_mappings(self) -> InterpSuiteRun:
        """Require each suite member to name one non-empty instrument exactly once.

        A suite entry is a structural declaration.  Accepting an empty mapping, a mapping
        with two names, or the same name twice would make the runner choose a member only
        after loading external state, so reject those forms at schema time.
        """
        names: set[str] = set()
        for entry in self.instruments:
            if len(entry) != 1:
                raise ValueError("each suite instrument entry must contain exactly one name")
            name = next(iter(entry))
            if not isinstance(name, str) or not name.strip():
                raise ValueError("suite instrument names must be non-empty strings")
            if name in names:
                raise ValueError(f"suite instrument {name!r} is duplicated")
            names.add(name)
        return self

    @model_validator(mode="after")
    def _predictions_or_exploratory(self) -> InterpSuiteRun:
        if not self.predictions and not self.exploratory:
            raise ValueError(
                "predictions must be non-empty unless exploratory is true (spec.md "
                "'Interp suite schema')"
            )
        return self

    @model_validator(mode="after")
    def _promotion_candidates_are_in_suite(self) -> InterpSuiteRun:
        instrument_names = {name for entry in self.instruments for name in entry.keys()}
        for candidate in self.promotion_candidates:
            address = MetricAddress.parse(candidate)
            key = f"{address.family}/{address.name}"
            if key not in instrument_names:
                raise ValueError(
                    f"promotion_candidates: {candidate!r} names an instrument "
                    f"({key!r}) outside this suite's instruments"
                )
        return self


class StudyRun(RunSpec):
    """A sweep over `models`, `envs` and `seeds` that expands `suites` under one `budget`
    (design "Contracts": schema.py)."""

    models: list[str] = Field(default_factory=list)
    envs: list[str] = Field(default_factory=list)
    seeds: list[int] = Field(default_factory=list)
    suites: list[str] = Field(default_factory=list)
    mode: Mode = "sim"
    budget: Budget = Field(default_factory=Budget)

    @field_validator("seeds", mode="before")
    @classmethod
    def _strict_seeds(cls, value: Any) -> list[int]:
        if not isinstance(value, list) or any(
            isinstance(seed, bool) or not isinstance(seed, int) for seed in value
        ):
            raise ValueError("study seeds must be a list of strict integers")
        return value

    @model_validator(mode="after")
    def _study_grid_is_valid(self) -> StudyRun:
        if not self.models:
            raise ValueError("study models must be non-empty")
        if not self.suites:
            raise ValueError("study suites must be non-empty")
        for field_name in ("models", "envs", "seeds", "suites"):
            values = getattr(self, field_name)
            if len(values) != len(set(values)):
                raise ValueError(f"study {field_name} must not contain duplicates")
        return self


#: The five kinds `parse_run` dispatches to (design "Contracts": schema.py).
RunModel = ArtifactRun | InstrumentRun | EvalSuiteRun | InterpSuiteRun | StudyRun


def parse_run(mapping: dict[str, Any]) -> RunModel:
    """Dispatch `mapping` on its `kind` to the matching schema above and validate it before
    anything is loaded -- the entry point spec.md's "Validation before compute" names
    (design "Contracts": schema.py). Raises naming the field on a missing `why`, an unknown
    `kind` or instrument, a malformed metric address, or a promotion candidate outside the
    suite.

    A `kind: suite` mapping carrying `hypothesis` is an `InterpSuiteRun`; one without it is
    an `EvalSuiteRun` -- `RunKind` has a single `SUITE` value for both (suites.md: eval and
    interp suites differ by directory, not by `kind`).
    """
    kind = mapping.get("kind")

    if kind == RunKind.ARTIFACT:
        return ArtifactRun.model_validate(mapping)
    if kind == RunKind.INSTRUMENT:
        return InstrumentRun.model_validate(mapping)
    if kind == RunKind.SUITE:
        if "hypothesis" in mapping:
            return InterpSuiteRun.model_validate(mapping)
        return EvalSuiteRun.model_validate(mapping)
    if kind == RunKind.STUDY:
        return StudyRun.model_validate(mapping)

    raise ValueError(f"unknown kind: {kind!r}")
