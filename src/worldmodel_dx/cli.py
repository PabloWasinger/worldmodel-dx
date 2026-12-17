"""Command-line interface for `worldmodel-dx` (`wmdx`).

Provides the installable `wmdx` entry point with subcommands `run`, `train`, `report`,
and `index`, resolving Hydra configurations independently of the current working
directory and delegating execution to the core runner, training loop, report renderer,
and run index.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from worldmodel_dx import __version__


def resolve_configs_root(config_dir: str | Path | None = None) -> Path:
    """Locate the Hydra `configs/` directory independently of the current working directory.

    Search order: explicit `config_dir`, the `WMDX_CONFIGS_ROOT` environment variable,
    the repository checkout's `configs/` directory, the wheel-bundled `_configs/`
    directory, and `./configs` in the current working directory.
    """
    if config_dir is not None:
        candidate = Path(config_dir).expanduser().resolve()
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(
            f"config directory not found: {candidate} (check --config-dir or WMDX_CONFIGS_ROOT)"
        )

    env_root = os.environ.get("WMDX_CONFIGS_ROOT")
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(
            f"WMDX_CONFIGS_ROOT does not point to an existing directory: {candidate}"
        )

    pkg_file = Path(__file__).resolve()
    candidates = [
        pkg_file.parents[2] / "configs",
        pkg_file.parent / "_configs",
        Path.cwd() / "configs",
    ]
    for candidate in candidates:
        if (candidate / "run.yaml").is_file():
            return candidate.resolve()

    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        f"could not locate configs/ containing run.yaml (searched: {searched}; "
        "pass --config-dir or set WMDX_CONFIGS_ROOT)"
    )


def parse_index_filters(tokens: list[str]) -> dict[str, Any]:
    """Parse `key=value` filter tokens for `query_runs`.

    Converts `kind` to `RunKind` and `seed` to `int`; all other keys are forwarded as
    string filters. Raises `ValueError` on malformed tokens or invalid typed values.
    """
    from worldmodel_dx.core.runs.records import RunKind

    filters: dict[str, Any] = {}
    for token in tokens:
        key, sep, value = token.partition("=")
        if not sep or not key:
            raise ValueError(f"malformed filter {token!r}, expected key=value")
        if key == "kind":
            filters[key] = RunKind(value)
        elif key == "seed":
            filters[key] = int(value)
        else:
            filters[key] = value
    return filters


def _default_outputs_root() -> Path:
    return Path.cwd() / "outputs"


def _compose_hydra(config_name: str, overrides: list[str], *, config_dir: Path) -> Any:
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return compose(config_name=config_name, overrides=overrides)


def _parse_hydra_subcommand_args(
    prog: str, description: str, argv: list[str]
) -> tuple[Path, Path | None, list[str]]:
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=None,
        help="directory holding runs/ and artifacts/ (default: ./outputs)",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Hydra configs directory (default: WMDX_CONFIGS_ROOT or installed configs/)",
    )
    args, overrides = parser.parse_known_args(argv)
    for token in overrides:
        if token.startswith("--"):
            parser.error(f"unrecognized option: {token}")
    outputs_root = args.outputs_root if args.outputs_root is not None else _default_outputs_root()
    return outputs_root, args.config_dir, overrides


def _cmd_run(argv: list[str]) -> int:
    try:
        outputs_root, config_dir_arg, overrides = _parse_hydra_subcommand_args(
            "wmdx run",
            "Compose configs/run.yaml with Hydra overrides and execute the run.",
            argv,
        )
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    try:
        from omegaconf import OmegaConf

        from worldmodel_dx.core.runner.run import run_resolved
        from worldmodel_dx.core.runner.schema import parse_run

        configs_root = resolve_configs_root(config_dir_arg)
        cfg = _compose_hydra("run", overrides, config_dir=configs_root)
        mapping: dict[str, Any] = OmegaConf.to_container(  # type: ignore[assignment]
            cfg, resolve=True, throw_on_missing=True
        )
        spec = parse_run(mapping)
        should_set_env = config_dir_arg is not None or "WMDX_CONFIGS_ROOT" not in os.environ
        prior_configs_root = os.environ.get("WMDX_CONFIGS_ROOT")
        if should_set_env:
            os.environ["WMDX_CONFIGS_ROOT"] = str(configs_root)
        try:
            record = run_resolved(spec, outputs_root=outputs_root)
        finally:
            if should_set_env:
                if prior_configs_root is None:
                    os.environ.pop("WMDX_CONFIGS_ROOT", None)
                else:
                    os.environ["WMDX_CONFIGS_ROOT"] = prior_configs_root
    except Exception as exc:
        print(f"wmdx run: {exc}", file=sys.stderr)
        return 1

    print(record.run_id)
    return 0


def _cmd_train(argv: list[str]) -> int:
    try:
        outputs_root, config_dir_arg, overrides = _parse_hydra_subcommand_args(
            "wmdx train",
            "Compose configs/train.yaml with Hydra overrides and run training.",
            argv,
        )
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    try:
        from omegaconf import OmegaConf

        from worldmodel_dx.train.schema import parse_train_config

        configs_root = resolve_configs_root(config_dir_arg)
        cfg = _compose_hydra("train", overrides, config_dir=configs_root)
        # Validate mandatory fields (such as `why`) before importing `torch`/`lightning`
        # or entering the training loop.
        parse_train_config(OmegaConf.to_container(cfg, resolve=True))  # type: ignore[arg-type]

        from worldmodel_dx.train.run import run_training

        record = run_training(cfg, outputs_root=outputs_root)
    except Exception as exc:
        print(f"wmdx train: {exc}", file=sys.stderr)
        return 1

    print(record.run_id)
    return 0


def _cmd_report(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="wmdx report",
        description="Render the Markdown report for an indexed run.",
    )
    parser.add_argument("run_id", help="the id of an indexed run")
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=None,
        help="directory holding runs/index.jsonl (default: ./outputs)",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    outputs_root = args.outputs_root if args.outputs_root is not None else _default_outputs_root()
    from worldmodel_dx.report import render

    try:
        print(render(args.run_id, outputs_root))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _cmd_index(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="wmdx index",
        description="Query the run index under --outputs-root.",
    )
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=None,
        help="directory holding runs/index.jsonl (default: ./outputs)",
    )
    parser.add_argument("tokens", nargs=argparse.REMAINDER, help="query [key=value ...]")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1

    outputs_root = args.outputs_root
    tokens: list[str] = []
    idx = 0
    raw_tokens = list(args.tokens)
    while idx < len(raw_tokens):
        token = raw_tokens[idx]
        if token in ("-h", "--help"):
            parser.print_help()
            return 0
        if token == "--outputs-root":
            if idx + 1 >= len(raw_tokens):
                print(
                    "wmdx index: error: argument --outputs-root: expected one argument",
                    file=sys.stderr,
                )
                return 2
            outputs_root = Path(raw_tokens[idx + 1])
            idx += 2
            continue
        if token.startswith("--outputs-root="):
            outputs_root = Path(token.split("=", 1)[1])
            idx += 1
            continue
        tokens.append(token)
        idx += 1

    if not tokens:
        print("usage: wmdx index query [--outputs-root DIR] [key=value ...]", file=sys.stderr)
        return 1

    subcommand, *rest = tokens
    if subcommand != "query":
        print(f"unknown subcommand: {subcommand!r}", file=sys.stderr)
        return 1

    try:
        filters = parse_index_filters(rest)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    from worldmodel_dx.core.runs.index import query_runs

    resolved_root = outputs_root if outputs_root is not None else _default_outputs_root()
    for record in query_runs(resolved_root, **filters):
        print(record.run_id)
    return 0


_SUBCOMMANDS = {
    "run": _cmd_run,
    "train": _cmd_train,
    "report": _cmd_report,
    "index": _cmd_index,
}


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `wmdx` console script.

    Dispatches `run`, `train`, `report`, and `index` subcommands, as well as `--version`
    and `--help`, returning a POSIX exit code (`0` on success, non-zero on error).
    """
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens or tokens[0] in ("-h", "--help"):
        print(
            "usage: wmdx [--version] {run,train,report,index} ...\n\n"
            "Subcommands:\n"
            "  run     Compose configs/run.yaml with Hydra overrides and execute a run\n"
            "  train   Compose configs/train.yaml with Hydra overrides and train a model\n"
            "  report  Render the Markdown report for an indexed run id\n"
            "  index   Query indexed runs (wmdx index query [key=value ...])"
        )
        return 0 if tokens else 2

    if tokens[0] in ("-V", "--version"):
        print(f"worldmodel-dx {__version__}")
        return 0

    subcommand, *rest = tokens
    handler = _SUBCOMMANDS.get(subcommand)
    if handler is None:
        print(
            f"wmdx: unknown subcommand {subcommand!r} (choose from: run, train, report, index)",
            file=sys.stderr,
        )
        return 2
    return handler(rest)


if __name__ == "__main__":
    raise SystemExit(main())
