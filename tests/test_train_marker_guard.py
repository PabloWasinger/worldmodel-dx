"""Known-answer test for project rules,
requirement "Training tests carry the train marker", scenario "Unmarked training call":
a test that calls `run_training` without `@pytest.mark.train` fails before any training runs,
with a message naming the marker.

Task 1.1: exercises the guard's wrapping function directly (an in-process call against a fake
`run_training`, as design.md decision 2 allows in place of `pytest`'s `pytester`), so no real
training happens here. Loads `tests/conftest.py` by file path rather than importing it as a
package (the test tree has no `tests/__init__.py`; `addopts` uses `--import-mode=importlib`
precisely so test modules do not need one), which keeps this test independent of whatever
pytest's own plugin machinery already did with the real conftest for this session.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

_CONFTEST_PATH = Path(__file__).resolve().parent / "conftest.py"


def _load_conftest_under_test() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_conftest_under_test", _CONFTEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_node(*, marked: bool) -> Any:
    """A minimal stand-in for `pytest.Item`: only `get_closest_marker` is used by the guard."""
    marker = pytest.mark.train.mark if marked else None
    return SimpleNamespace(get_closest_marker=lambda name: marker if name == "train" else None)


def test_unmarked_training_call_fails_before_training_with_marker_named() -> None:
    conftest = _load_conftest_under_test()
    calls: list[tuple[Any, Any]] = []

    def fake_run_training(*args: Any, **kwargs: Any) -> str:
        calls.append((args, kwargs))
        return "should not run"

    guarded = conftest._guarded_run_training(fake_run_training, _fake_node(marked=False))

    with pytest.raises(pytest.fail.Exception, match="train"):
        guarded({"why": "unused"}, outputs_root="unused")

    assert calls == [], "run_training must not run for a test lacking @pytest.mark.train"


def test_marked_training_call_runs_through_unchanged() -> None:
    conftest = _load_conftest_under_test()
    calls: list[tuple[Any, Any]] = []

    def fake_run_training(*args: Any, **kwargs: Any) -> str:
        calls.append((args, kwargs))
        return "record"

    guarded = conftest._guarded_run_training(fake_run_training, _fake_node(marked=True))

    result = guarded({"why": "unused"}, outputs_root="unused")

    assert result == "record"
    assert calls == [(({"why": "unused"},), {"outputs_root": "unused"})]
