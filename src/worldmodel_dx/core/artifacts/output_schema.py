"""Pure output-name contracts shared by artifact producers and runner preflight.

An :class:`OutputSchema` contains names only.  Constructing one never loads a model or
dataset, calls a producer, or inspects an artifact.  Producers expose a small
``output_schema`` function that derives this object from their already-bound, pure input
parameters; the runner uses the same object before and after production.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class OutputSchema:
    """The exact ordered output names declared by one producer invocation."""

    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.names:
            raise ValueError("output schema must declare at least one name")
        if any(not isinstance(name, str) or not name.strip() for name in self.names):
            raise ValueError("output schema names must be non-empty strings")
        if len(set(self.names)) != len(self.names):
            raise ValueError("output schema names must be unique; duplicate name found")

    @classmethod
    def from_names(cls, names: Iterable[str]) -> OutputSchema:
        """Build and validate a schema from any finite iterable of names."""
        try:
            normalized = tuple(names)
        except TypeError as exc:
            raise ValueError("output schema names must be an iterable") from exc
        return cls(normalized)

    def validate_actual_names(self, actual_names: Iterable[str]) -> None:
        """Reject any produced or cached array set that differs from this declaration."""
        try:
            actual = tuple(actual_names)
        except TypeError as exc:
            raise ValueError("actual output names must be an iterable") from exc
        if set(actual) != set(self.names) or len(actual) != len(self.names):
            expected = ", ".join(self.names)
            received = ", ".join(str(name) for name in actual)
            raise ValueError(
                "producer output names differ from declared schema: "
                f"declared [{expected}], actual [{received}]"
            )
