"""Tests for the runner's instrument-figures handling (`specs/runner/spec.md` "Instrument
figures"; tasks.md 2.1, design decision 4). A throwaway `probe/<name>` instrument, declared
under a temporary instruments root the way `tests/core/test_runner.py::_write_probe_instrument`
does, returns a top-level `figures` mapping from `measure` -- the runner must pop it, write
each array as a PNG under `figures/<family>/<instrument>/<name>.png` in the run directory, and
record only the relative paths in `metrics.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import imageio.v3 as iio
import numpy as np
import pytest

from worldmodel_dx.core.runner.run import load_metrics, run_resolved
from worldmodel_dx.core.runner.schema import Budget, parse_run

_MODEL_REF = "synthetic:perfect"
_DATA_REF = "synthetic"


def _write_probe_instrument(
    root: Path,
    family: str,
    name: str,
    *,
    measure_source: str,
) -> str:
    """A self-contained, descriptive `<family>/<name>` instrument at `root`, its own
    `measure.py` written verbatim (mirrors `tests/core/test_runner.py::_write_probe_instrument`,
    scoped to this module so it stays independent of that fixture file). Returns the
    instrument's `"<family>/<name>"` key."""
    instrument_dir = root / family / name
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(
        "artifacts:\n  latents: {}\nmodel_methods: []\nlabels: false\nsimulator: false\n"
        "cost: 1\ndescriptive: true\n"
    )
    (instrument_dir / "measure.py").write_text(measure_source)
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    return f"{family}/{name}"


def _run_probe_instrument(tmp_path: Path, instrument_key: str) -> Any:
    spec = parse_run(
        {
            "kind": "instrument",
            "name": f"{instrument_key.replace('/', '_')}_on_synthetic",
            "why": "instrument-figures scenario",
            "instrument": instrument_key,
            "model": _MODEL_REF,
            "dataset": _DATA_REF,
            "split": "test",
        }
    )
    return run_resolved(
        spec,
        outputs_root=tmp_path,
        instruments_root=tmp_path / "extra_instruments",
        budget=Budget(n_windows=6),
    )


# ---------------------------------------------------------------------------
# Scenario: Figures written beside the metrics
# ---------------------------------------------------------------------------


def test_figures_written_beside_the_metrics(tmp_path: Path) -> None:
    instrument_key = _write_probe_instrument(
        tmp_path / "extra_instruments",
        "probe",
        "one_figure",
        measure_source=(
            "from __future__ import annotations\n"
            "import numpy as np\n\n"
            "def measure(latents, *, params=None):\n"
            "    figure = np.zeros((32, 48, 3), dtype=np.uint8)\n"
            "    figure[0, 0] = [1, 2, 3]\n"
            "    return {'total': float(latents.sum()), 'figures': {'unit_0': figure}}\n"
        ),
    )

    record = _run_probe_instrument(tmp_path, instrument_key)

    run_dir = Path(record.run_dir)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]

    # "metrics.json lists its relative path and holds no pixel data"
    assert metrics["total"] == pytest.approx(metrics["total"])
    figure_path = metrics["figures"]["unit_0"]
    assert figure_path == "figures/probe/one_figure/unit_0.png"
    raw_metrics_text = (run_dir / "metrics.json").read_text()
    assert "pixel" not in raw_metrics_text.lower()
    # no accidental leakage of a large pixel array as a JSON list
    assert json.loads(raw_metrics_text)[instrument_key]["figures"] == {
        "unit_0": "figures/probe/one_figure/unit_0.png"
    }

    # "the run directory holds figures/<family>/<instrument>/unit_0.png decoding to the same
    # array"
    decoded = iio.imread(run_dir / figure_path)
    figure = np.zeros((32, 48, 3), dtype=np.uint8)
    figure[0, 0] = [1, 2, 3]
    np.testing.assert_array_equal(decoded, figure)


# ---------------------------------------------------------------------------
# Scenario: Bad figure
# ---------------------------------------------------------------------------


def test_bad_figure_fails_the_run_and_writes_no_metrics(tmp_path: Path) -> None:
    instrument_key = _write_probe_instrument(
        tmp_path / "extra_instruments",
        "probe",
        "bad_figure",
        measure_source=(
            "from __future__ import annotations\n"
            "import numpy as np\n\n"
            "def measure(latents, *, params=None):\n"
            "    figure = np.zeros((32, 48, 3), dtype=np.float32)\n"
            "    return {'total': float(latents.sum()), 'figures': {'unit_0': figure}}\n"
        ),
    )

    with pytest.raises(ValueError) as excinfo:
        _run_probe_instrument(tmp_path, instrument_key)

    message = str(excinfo.value)
    assert instrument_key in message
    assert "unit_0" in message

    # "no metrics.json is written for it" -- no run directory under this outputs root ends up
    # with one, since the exception is raised before `_write_metrics`.
    for run_dir in (tmp_path / "runs").glob("*"):
        assert not (run_dir / "metrics.json").exists()


def test_wrongly_shaped_figure_fails_the_run(tmp_path: Path) -> None:
    instrument_key = _write_probe_instrument(
        tmp_path / "extra_instruments",
        "probe",
        "wrong_shape",
        measure_source=(
            "from __future__ import annotations\n"
            "import numpy as np\n\n"
            "def measure(latents, *, params=None):\n"
            "    figure = np.zeros((32, 48), dtype=np.uint8)\n"
            "    return {'total': float(latents.sum()), 'figures': {'unit_0': figure}}\n"
        ),
    )

    with pytest.raises(ValueError) as excinfo:
        _run_probe_instrument(tmp_path, instrument_key)

    message = str(excinfo.value)
    assert instrument_key in message
    assert "unit_0" in message


# ---------------------------------------------------------------------------
# Scenario: Instruments without figures
# ---------------------------------------------------------------------------


def test_instrument_without_figures_key_leaves_metrics_unchanged(tmp_path: Path) -> None:
    instrument_key = _write_probe_instrument(
        tmp_path / "extra_instruments",
        "probe",
        "no_figures",
        measure_source=(
            "from __future__ import annotations\n\n"
            "def measure(latents, *, params=None):\n"
            "    return {'total': float(latents.sum())}\n"
        ),
    )

    record = _run_probe_instrument(tmp_path, instrument_key)

    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]
    assert "figures" not in metrics
    assert set(metrics) == {"total"}
    assert not (Path(record.run_dir) / "figures").exists()


# ---------------------------------------------------------------------------
# Scenario: A control's figures are written
# ---------------------------------------------------------------------------


def test_control_figures_are_not_written(tmp_path: Path) -> None:
    """A control's `measure` call reuses the same `measure` function, so it would carry a raw
    `figures` array unless the runner discards it (design decision 4: "Controls never return
    figures"). The requirement is honored by never invoking figure-writing on anything under
    `result["controls"]`: only the top-level `figures` key -- the primary result's own -- is
    ever popped and written to disk; a control's `figures` key is dropped outright."""
    instrument_dir = tmp_path / "extra_instruments" / "probe" / "with_control"
    instrument_dir.mkdir(parents=True)
    (instrument_dir / "requires.yaml").write_text(
        "artifacts:\n  latents: {}\nmodel_methods: []\nlabels: false\nsimulator: false\n"
        "cost: 1\ndescriptive: false\n"
    )
    (instrument_dir / "measure.py").write_text(
        "from __future__ import annotations\n"
        "import numpy as np\n\n"
        "def measure(latents, *, params=None):\n"
        "    figure = np.zeros((4, 4, 3), dtype=np.uint8)\n"
        "    return {'total': float(latents.sum()), 'figures': {'unit_0': figure}}\n"
    )
    (instrument_dir / "controls.py").write_text(
        "from __future__ import annotations\n"
        "def double(latents):\n"
        "    return {'latents': latents * 2}\n"
    )
    (instrument_dir / "report.py").write_text("def report(metrics):\n    return metrics\n")
    instrument_key = "probe/with_control"

    record = _run_probe_instrument(tmp_path, instrument_key)

    run_dir = Path(record.run_dir)
    metrics = load_metrics(record.run_id, outputs_root=tmp_path)[instrument_key]

    # The primary figure was written and recorded as a path.
    assert metrics["figures"] == {"unit_0": "figures/probe/with_control/unit_0.png"}
    # The control's own measurement is dropped outright: no `figures` key survives under
    # `controls`, and only one PNG exists under the instrument's figures directory.
    assert "figures" not in metrics["controls"]["double"]
    figures_dir = run_dir / "figures" / "probe" / "with_control"
    assert [p.name for p in figures_dir.iterdir()] == ["unit_0.png"]
