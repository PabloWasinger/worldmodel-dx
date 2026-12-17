"""Run identity contract: `RunKind`, the kind a run declares, and `RunRecord`, the frozen,
self-contained record written to the append-only index and to `run_record.json`
(design "Contracts": records.py).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class RunKind(StrEnum):
    """The kind a run declares (design decision 2): the four kinds of the evaluation layer
    plus `train`, for training runs (`port-train`) and legacy imports -- provenance, not a
    unit of evaluation."""

    ARTIFACT = "artifact"
    INSTRUMENT = "instrument"
    SUITE = "suite"
    STUDY = "study"
    TRAIN = "train"


@dataclass(frozen=True)
class RunRecord:
    """The frozen, self-contained run record (design decision 3): structural fields are
    first-class so the index can be queried by them; `tags` stays a free `dict[str, str]` for
    anything else. `source` is `"native"` or `"legacy"`; `legacy_dir` is `None` for native
    runs and the original run directory for an imported one.
    """

    run_id: str
    kind: RunKind
    run_dir: str
    created: str
    why: str
    seed: int | None
    model: str | None
    env: str | None
    dataset_id: str | None
    dataset_content_hash: str | None
    inputs: tuple[str, ...]
    tags: dict[str, str]
    source: str
    commit: str | None
    legacy_dir: str | None


def record_to_json(record: RunRecord) -> dict[str, Any]:
    """Serialize `record` into a JSON-ready dict, as written to one index line and to
    `run_record.json`."""
    payload = asdict(record)
    payload["kind"] = str(record.kind)
    payload["inputs"] = list(record.inputs)
    return payload


def record_from_json(payload: dict[str, Any]) -> RunRecord:
    """Parse a JSON-ready dict (one index line, or a `run_record.json`) back into a
    `RunRecord`."""
    fields = dict(payload)
    fields["kind"] = RunKind(fields["kind"])
    fields["inputs"] = tuple(fields.get("inputs") or ())
    return RunRecord(**fields)


def normalize_tags(tags: dict[str, str | None] | None) -> dict[str, str]:
    """Coerce tag values to strings and drop the ones that are `None`. Ported from the
    origin `normalize_tags` (design decision 7), minus its fixed key whitelist: the new
    contract accepts any tag key (design decision 3)."""
    if not tags:
        return {}
    return {key: str(value) for key, value in tags.items() if value is not None}


def composition_id_of(entries: list[tuple[str, str]]) -> str:
    """Stable id of a composition: sha over its ordered `(dataset_uid, selection)` pairs, so
    runs over the same mix are groupable. Ported unchanged from the origin registry (design
    decision 7); `RunRecord` itself does not carry a composition field -- decision 3 replaced
    per-source composition tracking with the generic `inputs`."""
    joined = ";".join(f"{uid}|{selection}" for uid, selection in sorted(entries))
    return "comp:" + hashlib.sha256(joined.encode()).hexdigest()[:16]
