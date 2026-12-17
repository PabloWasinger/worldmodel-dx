"""Resolved training-config schema (task 5.1 of `port-train`, design decision 6).

`TrainConfig` validates the fully resolved `configs/train.yaml` mapping (root defaults plus
the `train/encoder`, `train/predictor`, `train/objective` groups and an optional preset)
before `run_training` builds anything -- a config without `why` is rejected up front, the same
fail-closed shape `core.runs.spec.RunSpec`
gives the evaluation runner, but this schema is its own: a training run's resolved YAML
carries a `train:`/`model:` architecture section and Lightning `trainer:`/`loader:`/
`optimizer:` blocks that `RunSpec` has no field for.

`parse_train_config(mapping)` is the single entry point `run_training` calls; nested
architecture/trainer/loader/optimizer blocks stay loosely typed (`dict[str, Any]`) since
their shape is Hydra's own composed config (arbitrary `_target_` graphs), not something this
schema should duplicate or drift from.

`input_norm` (task 8.1) defaults to `True`, matching the origin's default
(`configs/train/lewm.yaml:71` at 2e5abcb).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class InitFromConfig(BaseModel):
    """`init_from: {run: <parent run id>, load: [submodule names]}` (design decision 5)."""

    model_config = ConfigDict(extra="forbid")

    run: str
    load: list[str] = Field(default_factory=list)

    @field_validator("run")
    @classmethod
    def _run_is_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("init_from.run must not be empty")
        return value


class TrainConfig(BaseModel):
    """The resolved training config `run_training` validates before building anything
    (design decision 6). Mirrors `configs/train.yaml`'s own top-level keys; unrecognized
    extra keys are allowed so a future config addition does not need a schema change in
    lockstep, but every field this module's callers read is named and typed here."""

    model_config = ConfigDict(extra="allow")

    why: str
    run_name: str = "train"
    output_dir: str = "outputs/train"
    seed: int = 0
    img_size: int
    embed_dim: int
    history_size: int
    num_preds: int = 1
    frameskip: int = 1
    patch_size: int
    num_workers: int = 0
    dataset: str

    train: dict[str, Any]
    trainer: dict[str, Any]
    loader: dict[str, Any]
    optimizer: dict[str, Any]

    init_from: InitFromConfig | None = None
    freeze: list[str] = Field(default_factory=list)
    # Task 8.1 (input normalization parity): origin default (`configs/train/lewm.yaml:71` at
    # 2e5abcb) -- non-pixel inputs (actions) are z-scored with train-episode statistics.
    input_norm: bool = True

    @field_validator("why")
    @classmethod
    def _why_is_not_empty(cls, value: str) -> str:
        # `"???"` is OmegaConf's own missing-value marker: `OmegaConf.to_container` does not
        # raise on it by default (unlike attribute access), so an unset `why: ???` reaches
        # this schema as that literal string rather than as an empty one.
        if not value.strip() or value.strip() == "???":
            raise ValueError("why must not be empty")
        return value

    @field_validator(
        "history_size",
        "num_preds",
        "frameskip",
        "img_size",
        "patch_size",
        "embed_dim",
        mode="before",
    )
    @classmethod
    def _positive_strict_integer(cls, value: Any, info: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{info.field_name} must be a positive integer")
        return value


def parse_train_config(mapping: dict[str, Any]) -> TrainConfig:
    """Validate a fully resolved training config mapping (e.g.
    `OmegaConf.to_container(cfg, resolve=True)`) into a `TrainConfig`. Raises
    `pydantic.ValidationError` (a `ValueError`) on a missing or empty `why`, or any other
    schema violation, before `run_training` builds the model or loads data."""
    return TrainConfig.model_validate(mapping)
