"""`scripts/run.py`: compose the resolved YAML from `configs/run.yaml` through Hydra, write
it into the run directory, and execute it through `run_resolved` (design decision 1: "the
resolved YAML is the contract; Hydra only composes it").

`run_from_config(cfg, *, outputs_root=...)` takes an already-composed `DictConfig` -- built
by `main`'s own `hydra.main`-decorated entry point from `sys.argv` in normal use, or (in
tests) directly through `hydra.compose`/`initialize_config_dir` -- and is the split point
design decision 1 requires: everything below it (`parse_run`, `run_resolved`, and everything
under `core/runner`) takes a plain mapping and never imports Hydra
(`tests/core/test_scripts.py`'s own module docstring, judgment call 2: "`hydra.main` is
never invoked, per the task"). `main` stays a thin wrapper so `hydra.main`'s own `sys.argv`
parsing and working-directory changes never run during a test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from worldmodel_dx.core.runner.run import run_resolved
from worldmodel_dx.core.runner.schema import parse_run
from worldmodel_dx.core.runs.records import RunRecord

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: The repository's own `outputs/` directory (`.gitignore`d), used when a caller does not
#: pass `outputs_root` explicitly (module docstring, judgment call 4 of `tests/core/
#: test_scripts.py`).
DEFAULT_OUTPUTS_ROOT = _REPO_ROOT / "outputs"


def run_from_config(
    cfg: DictConfig, *, outputs_root: str | Path = DEFAULT_OUTPUTS_ROOT
) -> RunRecord:
    """Resolve `cfg` (an already-composed `DictConfig`, e.g. from `configs/run.yaml`) into a
    plain mapping, validate it with `parse_run`, and run it through `run_resolved` -- which
    writes the resolved YAML into the run directory itself (`write_resolved_config`), so this
    function does not write it a second time (design decision 1)."""
    mapping: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    spec = parse_run(mapping)
    return run_resolved(spec, outputs_root=outputs_root)


@hydra.main(config_path="../configs", config_name="run", version_base=None)
def main(cfg: DictConfig) -> None:
    """Hydra entry point: composes `cfg` from `sys.argv` (`configs/run.yaml` and its groups)
    and runs it (design decision 1). Kept thin -- all testable logic lives in
    `run_from_config`, undecorated by `hydra.main`."""
    record = run_from_config(cfg)
    print(record.run_id)


if __name__ == "__main__":
    main()
