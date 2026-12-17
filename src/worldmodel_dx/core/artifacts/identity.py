"""Versioned, strict JSON identities for native artifact addresses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from worldmodel_dx.core.data.composition import (
    CombinedDataset,
    CompositionSpec,
    composition_records,
)

IDENTITY_SCHEMA_VERSION = 2

# Effective model identities use these helpers so callers cannot accidentally hash a
# path, a tensor's repr, or a platform-specific JSON serialization.  The helpers stay
# deliberately keeps imports lightweight: the resolver supplies tensors and files, while
# this module owns the byte/canonicalization and producer-execution boundaries used by
# artifact addresses.
EFFECTIVE_MODEL_IDENTITY_VERSION = "lewm-effective-v1"

_CONTENT_SNAPSHOT_CHUNK_SIZE = 1024 * 1024
_CONTENT_SNAPSHOT_VERSION = b"worldmodel-dx-content-snapshot-v1"

_RESERVED_IDENTITY_KEYS = frozenset(
    {
        "artifact_hash",
        "hash",
        "identity_schema",
        "identity_schema_version",
        "producer",
        "schema",
        "schema_version",
        "version",
    }
)


def _validate_json_value(value: Any) -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            if not isinstance(key, str):
                raise ValueError("artifact identity object keys must be strings")
            _validate_json_value(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _validate_json_value(nested)


def _strict_json(value: Any) -> str:
    _validate_json_value(value)
    try:
        return json.dumps(
            value,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("artifact identity inputs must be finite JSON") from exc


def canonical_json_bytes(value: Any) -> bytes:
    """Return the strict, sorted JSON bytes used by semantic identity builders."""
    return _strict_json(value).encode("utf-8")


def bytes_identity(raw: bytes, *, shape: tuple[int, ...] | list[int], dtype: str) -> dict[str, Any]:
    """Describe immutable bytes without including their source path in an identity."""
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "shape": [int(value) for value in shape],
        "dtype": str(dtype),
    }


def tensor_identity(tensor: Any) -> dict[str, Any]:
    """Describe a tensor's contiguous CPU bytes, shape and dtype."""
    try:
        array = tensor.detach().cpu().contiguous().numpy()
        raw = array.tobytes()
        shape = tuple(int(value) for value in array.shape)
        dtype = str(array.dtype)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("normalizer values must be tensor-like finite arrays") from exc
    return bytes_identity(raw, shape=shape, dtype=dtype)


def _stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CONTENT_SNAPSHOT_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _add_framed_bytes(digest: Any, value: bytes) -> None:
    digest.update(len(value).to_bytes(8, "big"))
    digest.update(value)


def content_snapshot(path: str | Path) -> dict[str, Any]:
    """Return a path-independent streamed content snapshot for a file or directory."""
    resolved = Path(path)
    if resolved.is_file():
        return {"kind": "file", "sha256": _stream_sha256(resolved)}
    if resolved.is_dir():
        digest = hashlib.sha256(_CONTENT_SNAPSHOT_VERSION)
        files = sorted(child for child in resolved.rglob("*") if child.is_file())
        for child in files:
            relative = child.relative_to(resolved).as_posix().encode("utf-8")
            _add_framed_bytes(digest, relative)
            _add_framed_bytes(digest, bytes.fromhex(_stream_sha256(child)))
        return {"kind": "directory", "sha256": digest.hexdigest(), "files": len(files)}
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    raise ValueError(f"content snapshots support only files and directories: {resolved}")


def _dtype_name(value: Any) -> str:
    text = str(value)
    return text.removeprefix("torch.")


def _tensor_dtype_signature(
    model: Any,
    *,
    named_accessor: str,
    ordered_accessor: str,
) -> dict[str, Any]:
    """Capture tensor dtypes while preserving names or the supported stable order."""
    named = getattr(model, named_accessor, None)
    if callable(named):
        try:
            entries = [[str(name), _dtype_name(tensor.dtype)] for name, tensor in named()]
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"unable to inspect {named_accessor}") from exc
        entries.sort(key=lambda entry: entry[0])
        return {"kind": "named", "entries": entries}

    ordered = getattr(model, ordered_accessor, None)
    if callable(ordered):
        try:
            entries = [_dtype_name(tensor.dtype) for tensor in ordered()]
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"unable to inspect {ordered_accessor}") from exc
        return {"kind": "ordered", "entries": entries}

    return {"kind": "absent", "entries": []}


def _autocast_identity(device: Any) -> dict[str, Any]:
    try:
        import torch

        device_type = getattr(device, "type", None)
        if not device_type:
            return {"device_type": None, "enabled": False, "dtype": None}
        enabled = bool(torch.is_autocast_enabled(device_type))
        dtype = _dtype_name(torch.get_autocast_dtype(device_type)) if enabled else None
    except (AttributeError, TypeError, RuntimeError) as exc:
        raise ValueError("unable to determine producer autocast policy") from exc
    return {"device_type": str(device_type), "enabled": enabled, "dtype": dtype}


def producer_execution_identity(
    model: Any,
    device: Any,
    *,
    storage_dtype: Any,
) -> dict[str, Any]:
    """Describe producer execution inputs without running the model.

    Parameter and buffer dtypes remain separate from autocast and an explicit
    ``compute_dtype`` declaration.  A declaration describes intended computation;
    it does not replace the persistent tensor state.  When no declaration exists,
    the compute boundary stays ``unknown`` unless the model is truly tensor-free.
    """
    try:
        parameter_signature = _tensor_dtype_signature(
            model,
            named_accessor="named_parameters",
            ordered_accessor="parameters",
        )
        buffer_signature = _tensor_dtype_signature(
            model,
            named_accessor="named_buffers",
            ordered_accessor="buffers",
        )
        explicit_dtype = getattr(model, "compute_dtype", None)
        autocast = _autocast_identity(device)
    except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
        raise ValueError("unable to determine producer execution identity") from exc

    if explicit_dtype is not None:
        compute_dtype = _dtype_name(explicit_dtype)
    elif parameter_signature["entries"]:
        compute_dtype = "unknown"
    elif buffer_signature["entries"]:
        compute_dtype = "buffer-only"
    else:
        compute_dtype = "parameterless"

    return {
        "backend": str(device),
        "autocast": autocast,
        "compute_dtype": compute_dtype,
        "compute_dtype_declaration": (
            _dtype_name(explicit_dtype) if explicit_dtype is not None else None
        ),
        "parameter_signature": parameter_signature,
        "buffer_signature": buffer_signature,
        "storage_dtype": _dtype_name(storage_dtype),
    }


def artifact_id(producer: str, version: int, inputs: dict[str, Any]) -> str:
    """Return the schema-v2 SHA-256 address for one semantic producer input set.

    The extension mapping cannot replace canonical producer, version, hash, or schema
    fields. Strict JSON is validated before hashing so a non-finite value can never
    produce an address whose serialization differs across readers.
    """
    if not isinstance(producer, str) or not producer:
        raise ValueError("producer must be a non-empty string")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("version must be an integer")
    if not isinstance(inputs, dict):
        raise ValueError("identity inputs must be a mapping")
    if any(not isinstance(key, str) for key in inputs):
        raise ValueError("identity input keys must be strings")
    reserved = sorted(set(inputs).intersection(_RESERVED_IDENTITY_KEYS))
    if reserved:
        raise ValueError(f"reserved identity keys cannot be supplied: {reserved}")
    payload = {
        "identity_schema_version": IDENTITY_SCHEMA_VERSION,
        "producer": producer,
        "version": version,
        **inputs,
    }
    canonical = _strict_json(payload)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def dataset_identity_of(dataset: CombinedDataset, spec: CompositionSpec) -> dict[str, Any]:
    """Return the content identity of a composed dataset and selected windows."""
    return {
        "sources": composition_records(dataset, spec),
        "num_steps": spec.num_steps,
        "frameskip": spec.frameskip,
    }
