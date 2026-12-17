"""The benchmark name registry: `register`, `available`, `get` (same shape as the violation
registry, `instruments/_common/violations.py`; design decision 1).

Unlike a violation, an adapter needs a root directory (`WMDX_BENCHMARKS/<name>/`) before it can
read anything, so what is registered under a name is a *factory* -- a callable that builds the
adapter from that root -- not an already-constructed instance. `get(name, root)` calls the
registered factory and returns the adapter.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from worldmodel_dx.core.benchmarks.protocol import BenchmarkAdapter

#: Builds a `BenchmarkAdapter` for the benchmark rooted at the given path.
AdapterFactory = Callable[[Path], BenchmarkAdapter]

REGISTRY: dict[str, AdapterFactory] = {}


def register(name: str, factory: AdapterFactory) -> AdapterFactory:
    """Register `factory` under `name` (idempotent per name: a collision raises)."""
    if name in REGISTRY:
        raise ValueError(f"Benchmark {name!r} is already registered")
    REGISTRY[name] = factory
    return factory


def available() -> list[str]:
    """Registered benchmark names, sorted."""
    return sorted(REGISTRY)


def get(name: str, root: str | Path) -> BenchmarkAdapter:
    """Build the adapter registered under `name`, rooted at `root`.

    Raises `KeyError` naming the registered benchmarks when `name` is unknown, so a caller
    never has to call `available()` separately to see what exists.
    """
    if name not in REGISTRY:
        raise KeyError(f"Unknown benchmark {name!r}; available: {available()}")
    return REGISTRY[name](Path(root))
