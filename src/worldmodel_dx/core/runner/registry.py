"""Instrument registry: discovery from `requires.yaml` (design "Contracts": registry.py).

`InstrumentSpec(family, name, requires, measure, controls, report, descriptive,
control_results)` is what
`discover(root)` returns for each `instruments/<family>/<name>/` directory that carries a
`requires.yaml`: the parsed requirements plus the directory's imported `measure`,
`controls` and `report` callables. `requires.yaml` fields: `artifacts` (name to producer
params), `model_methods`, `labels`, `simulator`, `cost`, `descriptive` -- an instrument
without a control must declare `descriptive: true`. A
directory without `requires.yaml` is ignored.
"""

from __future__ import annotations

import importlib.util
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class InstrumentSpec:
    """One discovered instrument: its family and name, the parsed `requires.yaml`, and its
    `measure`, `controls` and `report` callables (design "Contracts": registry.py).

    `controls` maps each public function of `controls.py` to its name (spec.md "Two
    controls": "an instrument's `controls.py` defines two public functions" -- "both are
    discovered by name"). `control_results` maps discovered control names to literal
    path-segment lists resolved against the primary measurement result. It is empty for
    instruments without such declarations. `controls` is `None` for a descriptive
    instrument that ships no `controls.py`
     -- callers must check for `None` before
    invoking it.
    """

    family: str
    name: str
    requires: dict[str, Any]
    measure: Callable[..., dict[str, Any]]
    controls: dict[str, Callable[..., Any]] | None
    report: Callable[..., Any]
    descriptive: bool
    control_results: dict[str, list[str]]


def discover(root: str | Path) -> dict[str, InstrumentSpec]:
    """Scan `root` (an `instruments/` directory) for `<family>/<name>/requires.yaml` and
    return one `InstrumentSpec` per directory found, keyed by `"<family>/<name>"`; a
    directory without `requires.yaml` is skipped, and an instrument with no control and no
    `descriptive: true` is rejected (design "Contracts": registry.py)."""
    root = Path(root)
    found: dict[str, InstrumentSpec] = {}
    for requires_path in sorted(root.glob("*/*/requires.yaml")):
        instrument_dir = requires_path.parent
        family = instrument_dir.parent.name
        name = instrument_dir.name
        requires = yaml.safe_load(requires_path.read_text()) or {}
        descriptive = bool(requires.get("descriptive", False))

        measure = _import_named(instrument_dir / "measure.py", "measure")
        report = _import_named(instrument_dir / "report.py", "report")

        controls_path = instrument_dir / "controls.py"
        if controls_path.exists():
            controls: dict[str, Callable[..., Any]] | None = _import_controls(controls_path)
        elif descriptive:
            controls = None
        else:
            raise ValueError(
                f"instrument '{family}/{name}' has no controls.py and does not declare "
                "descriptive: true in requires.yaml "
                "(an instrument without a control must declare descriptive: true)"
            )
        control_results = (
            {}
            if "control_results" not in requires
            else _validate_control_results(requires["control_results"], controls)
        )

        found[f"{family}/{name}"] = InstrumentSpec(
            family=family,
            name=name,
            requires=requires,
            measure=measure,
            controls=controls,
            report=report,
            descriptive=descriptive,
            control_results=control_results,
        )
    return found


def _load_module(path: Path) -> Any:
    """Import the module at `path` under a private, unique name -- instrument directories
    are not necessarily on the Python path (a test's `tmp_path` fixture, in particular), so
    this loads by file location rather than by dotted import."""
    module_name = f"_worldmodel_dx_instrument_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _import_named(path: Path, attribute: str) -> Callable[..., Any]:
    """Import `path` and return its `attribute` callable (`measure.py`'s `measure`,
    `report.py`'s `report`: both names are fixed by the instrument contract)."""
    module = _load_module(path)
    function = getattr(module, attribute, None)
    if not callable(function):
        raise ValueError(f"{path} does not define a callable '{attribute}'")
    return function


def _import_controls(path: Path) -> dict[str, Callable[..., Any]]:
    """Import `controls.py` and return every public function it defines, keyed by name --
    a control's name (`shuffled_dims`, a future instrument's own technique) is not fixed by
    the contract, unlike `measure` and `report`. At least one control is
    required; `discover` only calls this when `controls.py` exists, so an empty module is
    still an instrument error, not a silently empty mapping."""
    module = _load_module(path)
    candidates = {
        key: value
        for key, value in vars(module).items()
        if not key.startswith("_")
        and callable(value)
        and getattr(value, "__module__", None) == module.__name__
    }
    if not candidates:
        raise ValueError(f"{path} must define at least one control function, found none")
    return candidates


def _validate_control_results(
    declaration: Any, controls: dict[str, Callable[..., Any]] | None
) -> dict[str, list[str]]:
    """Validate literal internal-control paths against discovered control names."""
    if not isinstance(declaration, Mapping):
        raise ValueError("requires.yaml control_results must be a mapping")
    control_names = set(controls or {})
    validated: dict[str, list[str]] = {}
    for control_name, path in declaration.items():
        if not isinstance(control_name, str) or not control_name:
            raise ValueError("control_results names must be non-empty strings")
        if control_name not in control_names:
            raise ValueError(
                f"control_results names unknown control {control_name!r}; "
                f"discovered controls are {sorted(control_names)}"
            )
        if not isinstance(path, list):
            raise ValueError(f"control_results path for {control_name!r} must be a list")
        if not path:
            raise ValueError(f"control_results path for {control_name!r} must be non-empty")
        if any(not isinstance(segment, str) or not segment for segment in path):
            raise ValueError(
                f"control_results path for {control_name!r} must contain only non-empty strings"
            )
        validated[control_name] = list(path)
    return validated
