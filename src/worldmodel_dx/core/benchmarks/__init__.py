"""Contract for external benchmarks: manifest identity, the adapter protocol and its registry.

This package holds only the contract; adapters that read benchmark files live outside `core/`
(`src/worldmodel_dx/benchmarks/`), because they only read files and touch no model or environment.
"""

from __future__ import annotations

from worldmodel_dx.core.benchmarks.manifest import (
    BenchmarkManifest,
    build_manifest,
    load_manifest,
    verify,
)
from worldmodel_dx.core.benchmarks.protocol import BenchmarkAdapter, ClipBatch
from worldmodel_dx.core.benchmarks.registry import available, get, register

__all__ = [
    "BenchmarkManifest",
    "build_manifest",
    "load_manifest",
    "verify",
    "BenchmarkAdapter",
    "ClipBatch",
    "available",
    "get",
    "register",
]
