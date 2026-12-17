"""`scripts/cache.py`: CLI to inspect, pin, unpin, and prune cached artifacts.

A plain, non-Hydra `argparse` CLI backed by `worldmodel_dx.core.artifacts.store.ArtifactStore`.
Read-only operations (`inspect`, `prune --dry-run`) validate the published schema-v2 files on
disk without mutating `access.json` or creating missing directories; mutating operations
(`pin`, `unpin`, `prune`) delegate directly to `ArtifactStore`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from worldmodel_dx.core.artifacts.store import (
    ArtifactCorruptionError,
    ArtifactFormatError,
    ArtifactStore,
    ArtifactStoreError,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: The repository's own `outputs/` directory, matching `scripts/run.py`, `scripts/index.py`,
#: and `scripts/report.py`.
DEFAULT_OUTPUTS_ROOT = _REPO_ROOT / "outputs"

_STORE_FORMAT = "worldmodel_dx.artifact"
_FORMAT_VERSION = 2
_IDENTITY_SCHEMA_VERSION = 2
_ARRAYS_FILENAME = "arrays.npz"
_META_FILENAME = "meta.json"
_FORMAT_FILENAME = "format.json"
_CHECKSUM_FILENAME = "payload.sha256"
_PIN_FILENAME = "pin.json"
_ACCESS_FILENAME = "access.json"
_BYTES_PER_MB = 1024 * 1024


def _reject_non_finite(token: str) -> Any:
    raise ArtifactCorruptionError(f"non-finite JSON constant: {token}")


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_non_finite,
        )
    except ArtifactCorruptionError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ArtifactCorruptionError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise ArtifactCorruptionError(f"{label} must be a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ArtifactCorruptionError(f"cannot read payload: {path}") from exc
    return digest.hexdigest()


def _validate_hash_name(artifact_hash: str) -> str:
    separators = {"/", "\\"}
    if os.sep:
        separators.add(os.sep)
    if os.altsep:
        separators.add(os.altsep)
    if (
        not artifact_hash
        or artifact_hash in {".", ".."}
        or artifact_hash.startswith(".")
        or any(sep in artifact_hash for sep in separators)
    ):
        raise ValueError(f"invalid artifact hash: {artifact_hash!r}")
    return artifact_hash


def _require_artifacts_dir(outputs_root: Path) -> Path:
    artifacts_dir = outputs_root / "artifacts"
    if not artifacts_dir.is_dir():
        raise FileNotFoundError(f"artifact store not found: {artifacts_dir}")
    return artifacts_dir


def _infer_producer(meta: dict[str, Any]) -> str:
    for key in ("producer", "producer_name", "artifact"):
        value = meta.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    shapes = meta.get("shapes")
    shape_keys = set(shapes) if isinstance(shapes, dict) else set()
    inputs = meta.get("inputs")

    if "rollout_history" in meta:
        return "rollouts"
    if "placebo_protocol" in meta:
        return "transitions"
    if "violations" in meta and "partner_controls" in meta:
        return "surprise"
    if "contract" in meta:
        return "plans"
    if "disconnected" in meta:
        return "jacobian_lens"
    if "turns" in meta and "transform" in meta:
        return "transformed_pairs"
    if "selected_lr" in meta and "W_enc" in shape_keys:
        return "sae"
    if "selected_hyperparameters" in meta:
        return "head"
    if isinstance(meta.get("site"), dict):
        return "exemplars"
    if isinstance(meta.get("sites"), dict):
        return "inlp"
    if any(key.startswith("act.") for key in shape_keys) or (
        isinstance(inputs, dict)
        and "sites" in inputs
        and ("n_windows" in meta or "slot_frames" in meta)
    ):
        return "activations"
    if "slot_frames" in meta or "latents" in shape_keys:
        return "latents"
    return "unknown"


def _read_entry(directory: Path) -> dict[str, Any]:
    if not directory.exists():
        raise FileNotFoundError(directory)
    format_path = directory / _FORMAT_FILENAME
    meta_path = directory / _META_FILENAME
    npz_path = directory / _ARRAYS_FILENAME
    checksum_path = directory / _CHECKSUM_FILENAME
    if not all(path.is_file() for path in (format_path, meta_path, npz_path, checksum_path)):
        raise ArtifactFormatError(
            f"unsupported or incomplete artifact format at {directory}; "
            "reproduce the artifact under identity schema 2"
        )

    marker = _read_json(format_path, label="format marker")
    if (
        marker.get("store_format") != _STORE_FORMAT
        or marker.get("format_version") != _FORMAT_VERSION
    ):
        raise ArtifactFormatError(
            f"unsupported artifact format at {directory}; reproduce under format 2"
        )
    publication_id = marker.get("publication_id")
    if not isinstance(publication_id, str) or not publication_id:
        raise ArtifactFormatError(f"format marker has no publication identity: {directory}")

    meta = _read_json(meta_path, label="semantic metadata")
    if meta.get("identity_schema_version") != _IDENTITY_SCHEMA_VERSION:
        raise ArtifactFormatError(f"artifact does not use identity schema 2: {directory}")
    if not isinstance(meta.get("shapes"), dict) or not isinstance(meta.get("dtypes"), dict):
        raise ArtifactCorruptionError(f"metadata is missing shape/dtype declarations: {directory}")
    raw_bytes = meta.get("bytes")
    if not isinstance(raw_bytes, int) or isinstance(raw_bytes, bool) or raw_bytes < 0:
        raise ArtifactCorruptionError(f"metadata has an invalid byte count: {directory}")

    expected_checksum = marker.get("payload_sha256")
    if not isinstance(expected_checksum, str):
        raise ArtifactCorruptionError(f"format marker has no payload checksum: {directory}")
    try:
        checksum_file = checksum_path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise ArtifactCorruptionError(f"cannot read payload checksum: {checksum_path}") from exc
    actual_checksum = _sha256(npz_path)
    if expected_checksum != checksum_file or expected_checksum != actual_checksum:
        raise ArtifactCorruptionError(f"payload checksum mismatch for artifact {directory.name}")

    pinned = False
    pin_path = directory / _PIN_FILENAME
    if pin_path.exists():
        pin_marker = _read_json(pin_path, label="pin marker")
        pinned = pin_marker.get("pinned") is True

    last_used = ""
    access_path = directory / _ACCESS_FILENAME
    if access_path.exists():
        access_marker = _read_json(access_path, label="access marker")
        timestamp = access_marker.get("last_used")
        if not isinstance(timestamp, str):
            raise ArtifactCorruptionError(f"access marker has an invalid timestamp: {access_path}")
        last_used = timestamp

    return {
        "hash": directory.name,
        "producer": _infer_producer(meta),
        "bytes": raw_bytes,
        "pinned": pinned,
        "last_used": last_used,
    }


def _scan_store(outputs_root: Path) -> list[dict[str, Any]]:
    artifacts_dir = _require_artifacts_dir(outputs_root)
    entries: list[dict[str, Any]] = []
    for child in artifacts_dir.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        try:
            entries.append(_read_entry(child))
        except FileNotFoundError:
            continue
    entries.sort(key=lambda entry: (entry["last_used"], entry["hash"]))
    return entries


def _parse_budget_bytes(budget_mb: float) -> int:
    if not math.isfinite(budget_mb) or budget_mb < 0:
        raise ValueError(f"--budget-mb must be a non-negative finite number, got {budget_mb!r}")
    budget_bytes_float = budget_mb * _BYTES_PER_MB
    if not math.isfinite(budget_bytes_float):
        raise ValueError(f"--budget-mb overflows byte budget: {budget_mb!r}")
    return int(budget_bytes_float)


def _plan_prune(entries: list[dict[str, Any]], budget_bytes: int) -> list[str]:
    total = sum(entry["bytes"] for entry in entries)
    if total <= budget_bytes:
        return []
    candidates = sorted(
        (entry for entry in entries if not entry["pinned"]),
        key=lambda entry: (entry["last_used"], entry["hash"]),
    )
    planned: list[str] = []
    for entry in candidates:
        if total <= budget_bytes:
            break
        total -= entry["bytes"]
        planned.append(entry["hash"])
    return planned


def _format_inspect_table(
    entries: list[dict[str, Any]], *, total_bytes: int, pinned_count: int
) -> str:
    headers = ("HASH", "PRODUCER", "BYTES", "PINNED", "LAST_USED")
    rows = [
        (
            entry["hash"],
            entry["producer"],
            str(entry["bytes"]),
            "yes" if entry["pinned"] else "no",
            entry["last_used"],
        )
        for entry in entries
    ]
    widths = [
        max(len(header), *(len(row[i]) for row in rows)) if rows else len(header)
        for i, header in enumerate(headers)
    ]
    lines = ["  ".join(header.ljust(widths[i]) for i, header in enumerate(headers))]
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    lines.append(f"Total: {len(entries)} artifacts, {total_bytes} bytes, {pinned_count} pinned")
    return "\n".join(lines)


def _cmd_inspect(args: argparse.Namespace) -> int:
    entries = _scan_store(args.outputs_root)
    total_bytes = sum(entry["bytes"] for entry in entries)
    pinned_count = sum(1 for entry in entries if entry["pinned"])
    if args.json:
        payload = {
            "artifacts": entries,
            "total_count": len(entries),
            "total_bytes": total_bytes,
            "pinned_count": pinned_count,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_format_inspect_table(entries, total_bytes=total_bytes, pinned_count=pinned_count))
    return 0


def _cmd_pin(args: argparse.Namespace) -> int:
    artifact_hash = _validate_hash_name(args.artifact_hash)
    _require_artifacts_dir(args.outputs_root)
    store = ArtifactStore(args.outputs_root, memory=False)
    try:
        store.pin(artifact_hash)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"artifact not found: {artifact_hash}") from exc
    print(f"pinned {artifact_hash}")
    return 0


def _cmd_unpin(args: argparse.Namespace) -> int:
    artifact_hash = _validate_hash_name(args.artifact_hash)
    _require_artifacts_dir(args.outputs_root)
    store = ArtifactStore(args.outputs_root, memory=False)
    try:
        store.unpin(artifact_hash)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"artifact not found: {artifact_hash}") from exc
    print(f"unpinned {artifact_hash}")
    return 0


def _cmd_prune(args: argparse.Namespace) -> int:
    budget_bytes = _parse_budget_bytes(args.budget_mb)
    _require_artifacts_dir(args.outputs_root)
    if args.dry_run:
        entries = _scan_store(args.outputs_root)
        removed = _plan_prune(entries, budget_bytes)
    else:
        store = ArtifactStore(args.outputs_root, memory=False)
        try:
            removed = store.prune(budget_bytes)
        except (KeyError, TypeError) as exc:
            raise ArtifactCorruptionError(
                "artifact metadata has an invalid or missing byte count"
            ) from exc
    for artifact_hash in removed:
        print(artifact_hash)
    return 0


def _add_outputs_root_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=DEFAULT_OUTPUTS_ROOT,
        help="the outputs root containing artifacts/ (default: %(default)s)",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cache.py",
        description="Inspect, pin, unpin, and prune cached artifacts.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="list cached artifacts and totals")
    _add_outputs_root_arg(inspect_parser)
    inspect_parser.add_argument(
        "--json",
        action="store_true",
        help="emit machine-readable JSON instead of a table",
    )
    inspect_parser.set_defaults(handler=_cmd_inspect)

    pin_parser = subparsers.add_parser("pin", help="pin an artifact against pruning")
    pin_parser.add_argument("artifact_hash", help="artifact hash to pin")
    _add_outputs_root_arg(pin_parser)
    pin_parser.set_defaults(handler=_cmd_pin)

    unpin_parser = subparsers.add_parser("unpin", help="unpin an artifact")
    unpin_parser.add_argument("artifact_hash", help="artifact hash to unpin")
    _add_outputs_root_arg(unpin_parser)
    unpin_parser.set_defaults(handler=_cmd_unpin)

    prune_parser = subparsers.add_parser(
        "prune", help="remove least-recently-used unpinned artifacts until within budget"
    )
    prune_parser.add_argument(
        "--budget-mb",
        type=float,
        required=True,
        help="maximum cache size in MiB (non-negative float)",
    )
    _add_outputs_root_arg(prune_parser)
    prune_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report which artifacts would be removed without deleting them",
    )
    prune_parser.set_defaults(handler=_cmd_prune)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the cache CLI with `argv` (defaults to `sys.argv[1:]`)."""
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    try:
        return int(args.handler(args))
    except (FileNotFoundError, ArtifactStoreError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
