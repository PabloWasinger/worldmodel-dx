"""Tests for instrument discovery.

`discover(root)` scans `root` for `<family>/<name>/requires.yaml` and returns one
`InstrumentSpec` per directory found, keyed by `"<family>/<name>"`, with its `measure`,
`controls` and `report` imported (registry.py's own docstring). `controls` is a mapping of
control name to function (design "Contracts": registry.py -- "`InstrumentSpec.controls:
dict[str, Callable] | None`"; spec.md "Two controls": "an instrument's `controls.py`
defines two public functions" -- "both are discovered by name"). Four behaviors this file
checks: `dummy/latent_norm` is found in the repository's own instruments root with the
fields design decision 10 fixes and its controls a mapping holding `shuffled_dims`; a
directory without `requires.yaml` is skipped outright, never imported; a temporary
instrument whose `controls.py` defines two public functions is discovered with both, keyed
by name; an instrument with no control and no `descriptive: true` is rejected (spec.md
"Instrument registry": "an instrument without a control SHALL declare descriptive: true").

This file is task 1.1's red phase: `registry.py` still returns `controls` as the sole
imported callable (`_import_sole_control`), so the mapping assertions below fail until task
1.2 replaces it with `_import_controls`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import worldmodel_dx.instruments as instruments_pkg
from worldmodel_dx.core.runner.registry import discover

#: A minimal but complete `requires.yaml` (registry.py's documented fields): one artifact,
#: no model methods, no labels, no simulator, a nominal cost -- everything but
#: `descriptive`, which the individual tests below add or omit.
_VALID_REQUIRES_YAML = (
    "artifacts:\n  latents: {}\nmodel_methods: []\nlabels: false\nsimulator: false\ncost: 1\n"
)


def _write_instrument(
    root: Path,
    family: str,
    name: str,
    *,
    requires_yaml: str,
    with_controls: bool,
    controls_source: str | None = None,
) -> Path:
    """A synthetic `<family>/<name>/` instrument directory under `root`: `requires.yaml`,
    plus `measure.py` and `report.py` (always) and `controls.py` (only when
    `with_controls`), each a self-contained, importable module -- no relative imports, so
    `discover`'s dynamic import works regardless of where `root` sits on disk.

    `controls_source` overrides the default single-function `controls.py` body -- used to
    write an instrument whose `controls.py` defines more than one public function."""
    instrument_dir = root / family / name
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(requires_yaml)
    (instrument_dir / "measure.py").write_text(
        "def measure(latents, *, params=None):\n    return {'mean_norm': 0.0, 'per_source': {}}\n"
    )
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    if with_controls:
        (instrument_dir / "controls.py").write_text(
            controls_source
            if controls_source is not None
            else "def shuffled_dims(latents, *, params=None):\n    return latents\n"
        )
    return instrument_dir


def test_discover_finds_dummy_latent_norm_with_its_fields_and_importable_modules() -> None:
    """Spec.md "Instrument registry" scenario "Discovery": scanning the repository's own
    instruments root finds `dummy/latent_norm` with the `requires.yaml` fields design
    decision 10 fixes (`artifacts: {latents: {}}`, `labels: false`, `simulator: false`,
    `descriptive: false`), its `measure` and `report` importable, and its controls a
    mapping holding `shuffled_dims` (spec.md: "its controls are a mapping holding
    `shuffled_dims`")."""
    root = Path(instruments_pkg.__file__).parent

    found = discover(root)

    assert "dummy/latent_norm" in found
    spec = found["dummy/latent_norm"]
    assert spec.family == "dummy"
    assert spec.name == "latent_norm"
    assert "latents" in spec.requires["artifacts"]
    assert spec.requires["labels"] is False
    assert spec.requires["simulator"] is False
    assert spec.descriptive is False
    assert callable(spec.measure)
    assert callable(spec.report)
    assert isinstance(spec.controls, dict)
    assert set(spec.controls) == {"shuffled_dims"}
    assert callable(spec.controls["shuffled_dims"])


def test_discover_finds_two_controls_by_name(tmp_path: Path) -> None:
    """Spec.md "Instrument registry" scenario "Two controls": "an instrument's
    `controls.py` defines two public functions" -- "both are discovered by name" (design
    "Contracts": registry.py -- `InstrumentSpec.controls: dict[str, Callable] | None`)."""
    _write_instrument(
        tmp_path,
        "probe",
        "two_controls",
        requires_yaml=_VALID_REQUIRES_YAML,
        with_controls=True,
        controls_source=(
            "def first_control(latents, *, params=None):\n    return latents\n"
            "\n\n"
            "def second_control(latents, *, params=None):\n    return latents\n"
        ),
    )

    found = discover(tmp_path)

    spec = found["probe/two_controls"]
    assert isinstance(spec.controls, dict)
    assert set(spec.controls) == {"first_control", "second_control"}
    assert callable(spec.controls["first_control"])
    assert callable(spec.controls["second_control"])


def test_discover_accepts_control_result_paths_for_discovered_controls(tmp_path: Path) -> None:
    _write_instrument(
        tmp_path,
        "probe",
        "internal_controls",
        requires_yaml=_VALID_REQUIRES_YAML
        + "control_results:\n"
        + "  first_control: [scores, '*', value]\n",
        with_controls=True,
        controls_source=(
            "def first_control(latents):\n    return latents\n"
            "\n\n"
            "def second_control(latents):\n    return latents\n"
        ),
    )

    spec = discover(tmp_path)["probe/internal_controls"]

    assert spec.control_results == {"first_control": ["scores", "*", "value"]}


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ("control_results:\n  missing_control: [scores, value]\n", "unknown"),
        ("control_results: []\n", "mapping"),
        ("control_results:\n  first_control: scores\n", "list"),
        ("control_results:\n  first_control: []\n", "non-empty"),
        ("control_results:\n  first_control: [scores, 1]\n", "string"),
        ("control_results: null\n", "mapping"),
    ],
)
def test_discover_rejects_malformed_or_inconsistent_control_result_paths(
    tmp_path: Path, declaration: str, message: str
) -> None:
    _write_instrument(
        tmp_path,
        "probe",
        "invalid_internal_controls",
        requires_yaml=_VALID_REQUIRES_YAML + declaration,
        with_controls=True,
        controls_source=(
            "def first_control(latents):\n    return latents\n"
            "\n\n"
            "def second_control(latents):\n    return latents\n"
        ),
    )

    with pytest.raises(ValueError, match=message):
        discover(tmp_path)


def test_discover_ignores_a_directory_without_requires_yaml(tmp_path: Path) -> None:
    _write_instrument(
        tmp_path,
        "probe",
        "with_requires",
        requires_yaml=_VALID_REQUIRES_YAML,
        with_controls=True,
    )

    without_requires = tmp_path / "probe" / "without_requires"
    without_requires.mkdir(parents=True)
    # No requires.yaml here: discover must never import this, it would raise if it did.
    (without_requires / "measure.py").write_text("raise RuntimeError('must not be imported')\n")

    found = discover(tmp_path)

    assert set(found) == {"probe/with_requires"}


def test_discover_rejects_an_instrument_with_no_control_and_no_descriptive(
    tmp_path: Path,
) -> None:
    """Spec.md "Instrument registry": "an instrument without a control SHALL declare
    descriptive: true" -- no `controls.py` and no `descriptive: true` in `requires.yaml`."""
    _write_instrument(
        tmp_path,
        "probe",
        "no_control",
        requires_yaml=_VALID_REQUIRES_YAML,
        with_controls=False,
    )

    with pytest.raises(ValueError, match=r"(?i)control|descriptive"):
        discover(tmp_path)
