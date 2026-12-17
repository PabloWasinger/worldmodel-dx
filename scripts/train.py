"""`scripts/train.py`: Hydra entry point for `run_training` (task 5.1 of `port-train`).

Thin wrapper, mirroring `scripts/run.py`'s own split (design decision 6 of `port-train`):
`hydra.main` composes `cfg` from `sys.argv` (`configs/train.yaml` and its groups) and hands
it to `run_training`, which does all the testable work and never imports Hydra's `main`
decorator itself.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from worldmodel_dx.train.run import run_training


@hydra.main(config_path="../configs", config_name="train", version_base=None)
def main(cfg: DictConfig) -> None:
    record = run_training(cfg)
    print(record.run_id)


if __name__ == "__main__":
    main()
