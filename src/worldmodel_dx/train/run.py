"""`run_training(cfg, *, outputs_root=...)`: the body of `scripts/train.py` (task 5.1 of
`port-train`, origin `training/run.py` at 2e5abcb).

Validates the resolved config (`train/schema.py`) before building anything -- a config
without `why` is rejected up front
 -- then loads the training composition (`train/data.py`), builds the vendored JEPA
graph with the dataset's own action dimension (`train/build.py`), optionally warm-starts it
from a parent run (`train/init_from.py`, design decision 5) and wraps it in the Lightning
module (`train/module.py`, `freeze` applied there), fits it under `lightning.Trainer`, and
writes the run under the run contract: a unique run directory (`core.runs.make_run_dir`),
the fully resolved config with a `model:` section whose targets already point at the
vendored classes (`config.yaml`, design "Contracts" -- `load_lewm_run`'s `remap_targets`
becomes a no-op), `provenance.json`, a `checkpoints/` directory, and one `train` record in
the index (`append_to_index`) with the given `why` and the parent run's id in `inputs` when
`init_from` is set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import lightning as L
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from omegaconf import DictConfig, OmegaConf

from worldmodel_dx.core.data.composition import composition_records
from worldmodel_dx.core.runs.index import append_to_index, make_run_dir
from worldmodel_dx.core.runs.provenance import collect_provenance, write_provenance
from worldmodel_dx.core.runs.records import RunKind, RunRecord
from worldmodel_dx.train.build import build_model
from worldmodel_dx.train.data import JEPATrainDataModule
from worldmodel_dx.train.init_from import DEFAULT_LOAD, apply_init_from
from worldmodel_dx.train.module import JEPALightningModule
from worldmodel_dx.train.schema import TrainConfig, parse_train_config

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: The repository's own `outputs/` directory (`.gitignore`d), used when a caller does not
#: pass `outputs_root` explicitly -- same convention as `scripts/run.py::DEFAULT_OUTPUTS_ROOT`.
DEFAULT_OUTPUTS_ROOT = _REPO_ROOT / "outputs"


def _build_module(model: Any, validated: TrainConfig) -> JEPALightningModule:
    objective = validated.train["objective"]
    sigreg = objective.get("sigreg", {})
    optimizer = validated.optimizer
    return JEPALightningModule(
        model=model,
        lr=float(optimizer["lr"]),
        weight_decay=float(optimizer["weight_decay"]),
        sigreg_weight=float(objective.get("sigreg_weight", 0.0)),
        sigreg_knots=int(sigreg.get("knots", 17)),
        sigreg_num_proj=int(sigreg.get("num_proj", 1024)),
        detach_target=bool(objective.get("detach_target", False)),
        scheduler=str(optimizer.get("scheduler", "warmup_cosine")),
        warmup_pct=float(optimizer.get("warmup_pct", 0.01)),
        freeze=tuple(validated.freeze),
    )


def _build_trainer(validated: TrainConfig, *, run_dir: Path) -> L.Trainer:
    trainer_cfg = validated.trainer
    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="epoch={epoch:03d}-val_pred_mse={val/prediction_mse:.4f}",
        monitor="val/prediction_mse",
        mode="min",
        save_last=True,
        save_top_k=1,
        auto_insert_metric_name=False,
    )
    return L.Trainer(
        max_epochs=trainer_cfg.get("max_epochs", 1),
        accelerator=trainer_cfg.get("accelerator", "auto"),
        devices=trainer_cfg.get("devices", "auto"),
        precision=trainer_cfg.get("precision", "32-true"),
        gradient_clip_val=trainer_cfg.get("gradient_clip_val"),
        log_every_n_steps=trainer_cfg.get("log_every_n_steps", 10),
        limit_train_batches=trainer_cfg.get("limit_train_batches"),
        limit_val_batches=trainer_cfg.get("limit_val_batches"),
        default_root_dir=str(run_dir),
        callbacks=[checkpoint],
        logger=CSVLogger(save_dir=str(run_dir), name="logs"),
        enable_progress_bar=False,
    )


#: `train/build.py::build_model` instantiates each submodule of `cfg.train` directly rather
#: than through a graph-level `_target_` (its own docstring: "a hand-built `ModelSpec`"), so
#: the group configs carry no top-level `_target_` for `JEPA` itself. `load_lewm_run`
#: (`core/model/families/lewm/loading.py`) does need one -- it hands the whole `model:`
#: mapping to a single `hydra.utils.instantiate` call -- so this is added when writing
#: `config.yaml`, never to the composed `cfg.train` `build_model` itself reads.
_JEPA_TARGET = "worldmodel_dx.core.model.families.lewm.jepa.JEPA"


def _write_config(
    cfg: DictConfig,
    run_dir: Path,
    *,
    action_scaler: tuple[Any, Any] | None = None,
) -> None:
    """Write the fully resolved config, with its `train:` architecture section renamed to
    `model:` and given a top-level `_target_` (design "Contracts"), so `load_lewm_run` reads
    `config.yaml["model"]` and rebuilds the exact same graph through the vendored
    `_target_`s -- no `remap_targets` rewrite needed, since they already point at
    `worldmodel_dx.core.model.families.lewm.*`.

    Task 8.1: when `action_scaler` (the datamodule's train-only `(mean, std)`) is given, it
    is persisted at the top level as `action_scaler: {method: zscore, mean: [...], std:
    [...]}` -- the exact supported-normalizer shape `core/runner/resolve.py::
    _normalizer_from_config` reads for `input_norm: true`, so `resolve_model("run:<id>")`
    uses these persisted statistics directly rather than recomputing them from the training
    sources on every resolution.
    """
    resolved: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    train_cfg = resolved.pop("train")
    # `cfg.train` also carries `objective` (the loss config, `train/objective` group), which
    # is not a `JEPA` constructor argument (`jepa.py::JEPA.__init__`) -- only the five graph
    # submodules go into `model:`.
    model_cfg = {
        "_target_": _JEPA_TARGET,
        **{name: train_cfg[name] for name in DEFAULT_LOAD},
    }
    resolved["model"] = model_cfg
    frameskip = int(resolved.get("frameskip", 1))
    resolved["frameskip"] = frameskip
    data_cfg = resolved.get("data")
    if isinstance(data_cfg, dict):
        data_cfg["frameskip"] = frameskip
    else:
        resolved["data"] = {"frameskip": frameskip}
    if action_scaler is not None:
        mean, std = action_scaler
        resolved["action_scaler"] = {
            "method": "zscore",
            "mean": mean.reshape(-1).tolist(),
            "std": std.reshape(-1).tolist(),
        }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))


def run_training(
    cfg: DictConfig,
    *,
    outputs_root: str | Path = DEFAULT_OUTPUTS_ROOT,
) -> RunRecord:
    mapping: dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)  # type: ignore[assignment]
    validated = parse_train_config(mapping)

    L.seed_everything(int(validated.seed), workers=True)

    loader_cfg = validated.loader
    datamodule = JEPATrainDataModule(
        validated.dataset,
        history_size=validated.history_size,
        num_preds=validated.num_preds,
        frameskip=validated.frameskip,
        img_size=validated.img_size,
        batch_size=int(loader_cfg.get("batch_size", 32)),
        num_workers=int(loader_cfg.get("num_workers", validated.num_workers)),
        input_norm=validated.input_norm,
    )
    action_dim = datamodule.action_dim
    # `datamodule.action_dim` already triggered `setup()`, which computed the train-only
    # normalizer when `input_norm` is set (task 8.1); read it back to persist, rather than
    # recomputing it a second time.
    action_scaler = datamodule.action_stats() if validated.input_norm else None

    # `configs/train.yaml` leaves `train.action_encoder.input_dim` unresolved (`???`,
    # `train/build.py`'s own docstring); fill it in the composed config itself so both the
    # graph this run trains and the config.yaml it writes agree (origin `training/run.py`'s
    # own `open_dict` fill-in).
    cfg.train.action_encoder.input_dim = action_dim
    model = build_model(cfg, action_dim)

    if validated.init_from is not None:
        names = validated.init_from.load or list(DEFAULT_LOAD)
        apply_init_from(model, outputs_root, validated.init_from.run, names=names)

    module = _build_module(model, validated)

    run_id, run_dir = make_run_dir(outputs_root, validated.run_name)
    _write_config(cfg, run_dir, action_scaler=action_scaler)

    trainer = _build_trainer(validated, run_dir=run_dir)
    trainer.fit(module, datamodule=datamodule)

    records = composition_records(datamodule.dataset, datamodule.spec)
    single = records[0] if len(records) == 1 else None
    inputs = (f"run:{validated.init_from.run}",) if validated.init_from is not None else ()

    provenance = collect_provenance(
        seed=int(validated.seed),
        dataset_id=single["dataset_id"] if single else None,
        dataset_content_hash=single["content_hash"] if single else None,
        extra={"action_dim": action_dim},
    )
    write_provenance(run_dir, provenance)

    record = RunRecord(
        run_id=run_id,
        kind=RunKind.TRAIN,
        run_dir=str(run_dir),
        created=provenance["created"],
        why=validated.why,
        seed=int(validated.seed),
        model=None,
        env=None,
        dataset_id=single["dataset_id"] if single else None,
        dataset_content_hash=single["content_hash"] if single else None,
        inputs=inputs,
        tags={},
        source="native",
        commit=provenance.get("commit_hash"),
        legacy_dir=None,
    )
    append_to_index(outputs_root, record)
    return record
