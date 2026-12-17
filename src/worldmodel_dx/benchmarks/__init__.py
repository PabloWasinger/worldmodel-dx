"""Benchmark adapters: they only read files, so they live outside `core/`. Importing this package
registers every adapter it defines."""

from __future__ import annotations

from worldmodel_dx.benchmarks.synthetic import SyntheticBenchmarkAdapter, write_synthetic_benchmark

__all__ = ["SyntheticBenchmarkAdapter", "write_synthetic_benchmark"]
