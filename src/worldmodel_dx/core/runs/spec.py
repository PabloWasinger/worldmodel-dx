"""Resolved YAML envelope contract: `RunSpec`, the pydantic schema every resolved config
must satisfy, with a mandatory, non-empty `why` (design "Contracts": spec.py; decision 4).

`params` stays a free `dict[str, Any]`; per-kind schemas are added later by the runner
(`add-runner-and-suite-schema`). A missing or empty `why`, or a `kind` outside the five of
`RunKind`, fails validation before anything is written (spec "Every run declares why",
"Run kinds").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from worldmodel_dx.core.runs.records import RunKind

CONFIG_FILENAME = "config.yaml"


class RunSpec(BaseModel):
    """The resolved-YAML envelope (design decision 4): `kind`, `name`, a mandatory non-empty
    `why`, the optional structural fields shared with `RunRecord`, free string `tags` and free
    `params`."""

    kind: RunKind
    name: str
    why: str
    seed: int | None = None
    model: str | None = None
    env: str | None = None
    dataset: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("why")
    @classmethod
    def _why_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("why must not be empty")
        return value


def load_run_spec(path: Path) -> RunSpec:
    """Read a resolved YAML at `path` and validate it into a `RunSpec`. Raises `ValueError`
    (`pydantic.ValidationError`) on a missing or empty `why`, or an unknown `kind`."""
    payload = yaml.safe_load(Path(path).read_text()) or {}
    return RunSpec.model_validate(payload)


def write_resolved_config(run_dir: Path, spec: RunSpec) -> Path:
    """Write `spec` as `config.yaml` in `run_dir`, so `load_run_spec` reads it back equal."""
    path = Path(run_dir) / CONFIG_FILENAME
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False))
    return path
