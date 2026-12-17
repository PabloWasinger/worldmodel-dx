"""End-to-end tests for `scripts/cache.py` against a real `ArtifactStore`.

Failure modes pinned here:
- `inspect` mutates `access.json` or fails on an empty store directory;
- `inspect` misreports `producer`, `bytes`, `pinned`, `last_used`, or summary totals in text or
  `--json` output, or fails to ignore hidden staging directories;
- `pin` or `unpin` fails to update retention state, mutates `meta.json`, or accepts a missing or
  path-traversal hash;
- `prune --dry-run` deletes directories on disk or disagrees with `ArtifactStore.prune`;
- `prune` deletes a pinned artifact, removes the wrong LRU order, or accepts a negative/non-finite
  `--budget-mb`;
- any subcommand exits 0, omits a `stderr` diagnostic, or creates directories/lockfiles on a
  missing or corrupted store.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from worldmodel_dx.core.artifacts.identity import artifact_id
from worldmodel_dx.core.artifacts.store import ArtifactStore
from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "cache.py"


def _load_cache_script() -> ModuleType:
    """Load `scripts/cache.py` by file path (`scripts/` is not an installed package)."""
    spec = importlib.util.spec_from_file_location("_worldmodel_dx_scripts_cache", _SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {_SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_worldmodel_dx_scripts_cache"] = module
    spec.loader.exec_module(module)
    return module


# Loaded at module scope so the TDD red phase fails before `scripts/cache.py` exists.
cache_script = _load_cache_script()


def _toy_arrays(seed: int) -> dict[str, np.ndarray]:
    """Fixed-size deterministic arrays (48 bytes total per artifact)."""
    return {
        "x": (np.arange(6, dtype=np.float32) + seed).reshape(2, 3),
        "y": np.array([seed, seed + 1, seed + 2], dtype=np.int64),
    }


def _put_artifact(
    store: ArtifactStore,
    *,
    name: str,
    seed: int,
    meta: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Publish one deterministic artifact and return `(hash, bytes)`."""
    artifact_hash = artifact_id(name, 1, {"seed": seed})
    artifact = store.put(artifact_hash, _toy_arrays(seed), meta or {"inputs": {"seed": seed}})
    return artifact.hash, int(artifact.meta["bytes"])


def _run_subprocess(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    src_dir = str(_REPO_ROOT / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
    return subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


def test_inspect_lists_artifacts_totals_and_preserves_access_timestamps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    hash_a, bytes_a = _put_artifact(
        store,
        name="latents",
        seed=1,
        meta={"inputs": {"seed": 1}, "slot_frames": [0, 1]},
    )
    time.sleep(0.01)
    hash_b, bytes_b = _put_artifact(
        store,
        name="custom",
        seed=2,
        meta={"inputs": {"seed": 2}},
    )
    store.pin(hash_a)

    # Hidden staging entries should be ignored, matching ArtifactStore.prune.
    (tmp_path / "artifacts" / ".staging.tmp").mkdir()

    access_a_before = (store.path(hash_a) / "access.json").read_bytes()
    access_b_before = (store.path(hash_b) / "access.json").read_bytes()

    rc_json = cache_script.main(["inspect", "--outputs-root", str(tmp_path), "--json"])
    captured_json = capsys.readouterr()
    assert rc_json == 0
    assert captured_json.err == ""

    payload = json.loads(captured_json.out)
    assert payload["total_count"] == 2
    assert payload["total_bytes"] == bytes_a + bytes_b
    assert payload["pinned_count"] == 1
    assert [item["hash"] for item in payload["artifacts"]] == [hash_a, hash_b]

    first, second = payload["artifacts"]
    assert first["producer"] == "latents"
    assert first["bytes"] == bytes_a
    assert first["pinned"] is True
    assert isinstance(first["last_used"], str) and first["last_used"]

    assert second["producer"] == "unknown"
    assert second["bytes"] == bytes_b
    assert second["pinned"] is False
    assert second["last_used"] >= first["last_used"]

    # Human-readable mode reports every artifact and totals.
    rc_text = cache_script.main(["inspect", "--outputs-root", str(tmp_path)])
    captured_text = capsys.readouterr()
    assert rc_text == 0
    assert captured_text.err == ""
    assert hash_a in captured_text.out
    assert hash_b in captured_text.out
    assert "latents" in captured_text.out
    assert str(bytes_a + bytes_b) in captured_text.out

    # Read-only guarantee: inspecting never rewrites access.json.
    assert (store.path(hash_a) / "access.json").read_bytes() == access_a_before
    assert (store.path(hash_b) / "access.json").read_bytes() == access_b_before


def test_inspect_empty_artifacts_directory_returns_zero_totals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "artifacts").mkdir()

    rc_json = cache_script.main(["inspect", "--outputs-root", str(tmp_path), "--json"])
    captured = capsys.readouterr()
    assert rc_json == 0
    assert captured.err == ""
    assert json.loads(captured.out) == {
        "artifacts": [],
        "total_count": 0,
        "total_bytes": 0,
        "pinned_count": 0,
    }

    rc_text = cache_script.main(["inspect", "--outputs-root", str(tmp_path)])
    captured_text = capsys.readouterr()
    assert rc_text == 0
    assert "0" in captured_text.out


def test_inspect_identifies_real_latents_and_activations_artifacts_from_synthetic_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    latents_spec = parse_run(
        {
            "kind": "artifact",
            "name": "cache_cli_latents_smoke",
            "why": "verify inspect reports producer for a real latents artifact",
            "artifact": "latents",
            "model": "synthetic:perfect",
            "dataset": "synthetic",
            "mode": "logs",
            "budget": {"n_windows": 2, "n_episodes": 1, "horizons": [1], "seeds": 1},
        }
    )
    run_resolved(latents_spec, outputs_root=tmp_path)

    activations_spec = parse_run(
        {
            "kind": "artifact",
            "name": "cache_cli_activations_smoke",
            "why": "verify inspect reports producer for a real activations artifact",
            "artifact": "activations",
            "model": "synthetic:layered",
            "dataset": "synthetic",
            "mode": "logs",
            "budget": {"n_windows": 2, "n_episodes": 1, "horizons": [1], "seeds": 1},
            "params": {
                "sites": ["encoder.blocks.0.resid_post"],
                "tokens": "cls",
            },
        }
    )
    run_resolved(activations_spec, outputs_root=tmp_path)

    rc = cache_script.main(["inspect", "--outputs-root", str(tmp_path), "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["total_count"] == 2
    producers = [item["producer"] for item in payload["artifacts"]]
    assert producers == ["latents", "activations"]
    assert all(item["bytes"] > 0 and item["pinned"] is False for item in payload["artifacts"])


# ---------------------------------------------------------------------------
# pin / unpin
# ---------------------------------------------------------------------------


def test_pin_and_unpin_round_trip_preserves_semantic_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=10)
    meta_before = (store.path(artifact_hash) / "meta.json").read_bytes()

    assert cache_script.main(["pin", artifact_hash, "--outputs-root", str(tmp_path)]) == 0
    out_pin = capsys.readouterr()
    assert artifact_hash in out_pin.out
    assert out_pin.err == ""

    assert cache_script.main(["inspect", "--outputs-root", str(tmp_path), "--json"]) == 0
    after_pin = json.loads(capsys.readouterr().out)
    assert after_pin["pinned_count"] == 1
    assert after_pin["artifacts"][0]["pinned"] is True
    assert (store.path(artifact_hash) / "meta.json").read_bytes() == meta_before

    assert cache_script.main(["unpin", artifact_hash, "--outputs-root", str(tmp_path)]) == 0
    out_unpin = capsys.readouterr()
    assert artifact_hash in out_unpin.out
    assert out_unpin.err == ""

    assert cache_script.main(["inspect", "--outputs-root", str(tmp_path), "--json"]) == 0
    after_unpin = json.loads(capsys.readouterr().out)
    assert after_unpin["pinned_count"] == 0
    assert after_unpin["artifacts"][0]["pinned"] is False
    assert (store.path(artifact_hash) / "meta.json").read_bytes() == meta_before


# ---------------------------------------------------------------------------
# prune (--dry-run and real)
# ---------------------------------------------------------------------------


def test_prune_dry_run_matches_real_prune_respects_pin_and_lru_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    # Three equal-size artifacts: oldest is pinned, middle is LRU unpinned, newest is MRU unpinned.
    hash_pinned, size_bytes = _put_artifact(store, name="toy", seed=1)
    time.sleep(0.01)
    hash_lru, _ = _put_artifact(store, name="toy", seed=2)
    time.sleep(0.01)
    hash_mru, _ = _put_artifact(store, name="toy", seed=3)
    store.pin(hash_pinned)

    # Budget holds exactly two artifacts -> only `hash_lru` should be removed.
    budget_mb = (2 * size_bytes) / (1024 * 1024)

    rc_dry = cache_script.main(
        ["prune", "--budget-mb", str(budget_mb), "--outputs-root", str(tmp_path), "--dry-run"]
    )
    dry_captured = capsys.readouterr()
    assert rc_dry == 0
    assert dry_captured.err == ""
    assert dry_captured.out.splitlines() == [hash_lru]
    # Dry-run deletes nothing.
    assert store.path(hash_pinned).is_dir()
    assert store.path(hash_lru).is_dir()
    assert store.path(hash_mru).is_dir()

    rc_real = cache_script.main(
        ["prune", "--budget-mb", str(budget_mb), "--outputs-root", str(tmp_path)]
    )
    real_captured = capsys.readouterr()
    assert rc_real == 0
    assert real_captured.err == ""
    assert real_captured.out.splitlines() == [hash_lru]

    assert store.path(hash_pinned).is_dir()
    assert not store.path(hash_lru).exists()
    assert store.path(hash_mru).is_dir()

    # Budget of 0 removes remaining unpinned artifact while keeping pinned artifact intact.
    rc_zero = cache_script.main(["prune", "--budget-mb", "0", "--outputs-root", str(tmp_path)])
    zero_captured = capsys.readouterr()
    assert rc_zero == 0
    assert zero_captured.out.splitlines() == [hash_mru]
    assert store.path(hash_pinned).is_dir()
    assert not store.path(hash_mru).exists()
    assert store.get(hash_pinned) is not None


def test_prune_within_budget_removes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=9)

    rc = cache_script.main(["prune", "--budget-mb", "10", "--outputs-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out == ""
    assert captured.err == ""
    assert store.path(artifact_hash).is_dir()


# ---------------------------------------------------------------------------
# Error handling: missing/invalid hash, negative budget, missing/corrupted store
# ---------------------------------------------------------------------------


def test_pin_and_unpin_reject_missing_and_invalid_hashes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    existing_hash, _ = _put_artifact(store, name="toy", seed=1)
    pin_bytes_before = (store.path(existing_hash) / "pin.json").read_bytes()
    entries_before = sorted(p.name for p in (tmp_path / "artifacts").iterdir())

    for subcommand in ("pin", "unpin"):
        for bad_hash in ("deadbeef" * 8, "../escape", "nested/path", ".hidden"):
            rc = cache_script.main([subcommand, bad_hash, "--outputs-root", str(tmp_path)])
            captured = capsys.readouterr()
            assert rc != 0
            assert captured.err.strip() != ""

    assert (store.path(existing_hash) / "pin.json").read_bytes() == pin_bytes_before
    assert sorted(p.name for p in (tmp_path / "artifacts").iterdir()) == entries_before


@pytest.mark.parametrize("bad_budget", ["-1", "-0.5", "nan", "inf", "-inf"])
def test_prune_rejects_negative_and_non_finite_budget(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_budget: str
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=4)

    rc = cache_script.main(["prune", "--budget-mb", bad_budget, "--outputs-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert captured.err.strip() != ""
    assert store.path(artifact_hash).is_dir()


@pytest.mark.parametrize("budget_flag", ["--budget-mb=-inf", "--budget-mb=1e308"])
def test_prune_rejects_overflow_and_equals_negative_inf_with_exit_code_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], budget_flag: str
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=5)

    rc = cache_script.main(["prune", budget_flag, "--outputs-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err.strip() != ""
    assert store.path(artifact_hash).is_dir()


def test_subcommands_fail_cleanly_on_missing_store_without_creating_directories(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_root = tmp_path / "does_not_exist"
    existing_empty_root = tmp_path / "existing_without_artifacts"
    existing_empty_root.mkdir()

    for root, should_exist in ((missing_root, False), (existing_empty_root, True)):
        invocations = [
            ["inspect", "--outputs-root", str(root)],
            ["inspect", "--outputs-root", str(root), "--json"],
            ["pin", "a" * 64, "--outputs-root", str(root)],
            ["unpin", "a" * 64, "--outputs-root", str(root)],
            ["prune", "--budget-mb", "1", "--outputs-root", str(root), "--dry-run"],
            ["prune", "--budget-mb", "1", "--outputs-root", str(root)],
        ]
        for argv in invocations:
            rc = cache_script.main(argv)
            captured = capsys.readouterr()
            assert rc != 0, f"expected non-zero for {argv}"
            assert captured.err.strip() != "", f"expected stderr message for {argv}"
            assert root.exists() is should_exist
            assert not (root / "artifacts").exists(), f"{argv} must not create artifacts/"
            assert not (root / ".artifact-store.lock").exists(), f"{argv} must not create lockfile"


def test_subcommands_fail_cleanly_on_corrupted_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=7)
    # Corrupt payload checksum so integrity validation fails.
    (store.path(artifact_hash) / "payload.sha256").write_text("0" * 64 + "\n", encoding="utf-8")

    for argv in (
        ["inspect", "--outputs-root", str(tmp_path)],
        ["inspect", "--outputs-root", str(tmp_path), "--json"],
        ["pin", artifact_hash, "--outputs-root", str(tmp_path)],
        ["unpin", artifact_hash, "--outputs-root", str(tmp_path)],
        ["prune", "--budget-mb", "0", "--outputs-root", str(tmp_path), "--dry-run"],
        ["prune", "--budget-mb", "0", "--outputs-root", str(tmp_path)],
    ):
        rc = cache_script.main(argv)
        captured = capsys.readouterr()
        assert rc != 0, f"expected non-zero for corrupted store on {argv}"
        assert captured.err.strip() != ""


def test_inspect_rejects_malformed_json_and_incomplete_entries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=8)
    (store.path(artifact_hash) / "meta.json").write_text("{not-json", encoding="utf-8")

    rc = cache_script.main(["inspect", "--outputs-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc != 0
    assert captured.err.strip() != ""


@pytest.mark.parametrize(
    "damage",
    ["missing_format", "missing_checksum", "corrupt_pin", "corrupt_access"],
)
def test_inspect_and_prune_dry_run_reject_partial_and_corrupted_markers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=13)
    entry_dir = store.path(artifact_hash)

    if damage == "missing_format":
        (entry_dir / "format.json").unlink()
    elif damage == "missing_checksum":
        (entry_dir / "payload.sha256").unlink()
    elif damage == "corrupt_pin":
        (entry_dir / "pin.json").write_text("{broken", encoding="utf-8")
    elif damage == "corrupt_access":
        (entry_dir / "access.json").write_text('{"last_used": 123}', encoding="utf-8")

    for argv in (
        ["inspect", "--outputs-root", str(tmp_path)],
        ["inspect", "--outputs-root", str(tmp_path), "--json"],
        ["prune", "--budget-mb", "0", "--outputs-root", str(tmp_path), "--dry-run"],
    ):
        rc = cache_script.main(argv)
        captured = capsys.readouterr()
        assert rc == 1, f"expected exit 1 for {damage} on {argv}"
        assert captured.err.strip() != ""


def test_real_prune_exits_one_when_meta_lacks_bytes_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = ArtifactStore(tmp_path)
    artifact_hash, _ = _put_artifact(store, name="toy", seed=14)
    meta_path = store.path(artifact_hash) / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del meta["bytes"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    rc = cache_script.main(["prune", "--budget-mb", "0", "--outputs-root", str(tmp_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.err.strip() != ""
    assert store.path(artifact_hash).is_dir()


# ---------------------------------------------------------------------------
# Subprocess CLI entrypoint E2E
# ---------------------------------------------------------------------------


def test_cli_subprocess_end_to_end_workflow(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    hash_keep, _ = _put_artifact(store, name="toy", seed=11)
    time.sleep(0.01)
    hash_drop, _ = _put_artifact(store, name="toy", seed=12)

    pin_res = _run_subprocess("pin", hash_keep, "--outputs-root", str(tmp_path))
    assert pin_res.returncode == 0
    assert pin_res.stderr == ""

    inspect_res = _run_subprocess("inspect", "--outputs-root", str(tmp_path), "--json")
    assert inspect_res.returncode == 0
    data = json.loads(inspect_res.stdout)
    assert data["total_count"] == 2
    assert data["pinned_count"] == 1

    dry_res = _run_subprocess(
        "prune", "--budget-mb", "0", "--outputs-root", str(tmp_path), "--dry-run"
    )
    assert dry_res.returncode == 0
    assert dry_res.stdout.splitlines() == [hash_drop]
    assert store.path(hash_drop).is_dir()

    prune_res = _run_subprocess("prune", "--budget-mb", "0", "--outputs-root", str(tmp_path))
    assert prune_res.returncode == 0
    assert prune_res.stdout.splitlines() == [hash_drop]
    assert not store.path(hash_drop).exists()
    assert store.path(hash_keep).is_dir()

    bad_res = _run_subprocess("pin", "missing_hash", "--outputs-root", str(tmp_path))
    assert bad_res.returncode != 0
    assert bad_res.stderr.strip() != ""
